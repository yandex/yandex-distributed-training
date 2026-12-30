from collections.abc import Callable, Sequence
from typing import cast

import torch
import torch.nn as nn
from torch.distributed._composable_state import (
    _get_module_state,
    _insert_module_state,
)
from torch.distributed.device_mesh import DeviceMesh, _get_device_handle
from torch.distributed.fsdp._fully_shard._fsdp_api import (
    MixedPrecisionPolicy,
    OffloadPolicy,
)
from torch.distributed.fsdp._fully_shard._fsdp_common import (
    FSDPMeshInfo,
    ShardPlacementFnResult,
    TrainingState,
)
from torch.distributed.fsdp._fully_shard._fsdp_init import (
    _get_device_from_mesh,
    _get_managed_modules,
    _get_managed_states,
    _move_states_to_device,
)
from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam
from torch.distributed.fsdp._fully_shard._fsdp_param_group import (
    FSDPParamGroup,
)
from torch.distributed.fsdp._fully_shard._fsdp_state import FSDPState
from torch.distributed.fsdp._fully_shard._fully_shard import (
    FSDPModule,
    _unimplemented_deepcopy,
    cls_to_fsdp_cls,
)
from torch.distributed.tensor import DTensor

from ydt_core.distributed.fsdp import (
    FSDP2MixedPrecisionPolicyConfig,
)
from ydt_core.experimental.distributed.pipeline_parallel.fsdp._api import (
    FSDPBindingTransition,
    FSDPGradientInput,
    binding_transition,
    module_parameters,
    snapshot_module_parameters,
    validate_gradient_ids,
)
from ydt_core.experimental.distributed.pipeline_parallel.resources import (
    collective_resources,
    provider_topology,
)


class DummyFSDPState(FSDPState):
    def __init__(self) -> None:
        super().__init__()
        self._is_root: bool | None = None  # root set during lazy init
        self._modules_to_run_forward: set[nn.Module] = set()
        self._auto_reshard_after_forward: bool | None = False

    def init(
        self,
        modules: tuple[torch.nn.Module, ...],
        device: torch.device,
        mp_policy: MixedPrecisionPolicy,
        auto_reshard_after_forward: bool,
    ) -> None:
        for module in modules:
            # Projection-wise schedules attach several independently driven
            # parameter groups to one module. The registry is module-wide,
            # while PP invokes every provider directly, so only the first
            # provider owns the module's composable-state registration.
            existing_state = _get_module_state(module)
            if existing_state is None:
                _insert_module_state(module, self)
            elif not isinstance(existing_state, DummyFSDPState):
                raise ValueError(
                    "FSDP2OpProvider cannot manage a module owned by another "
                    "composable distributed API"
                )
        self._modules = modules
        self._device = device
        self._device_handle = _get_device_handle(device.type)
        self._mp_policy = mp_policy
        self._auto_reshard_after_forward = auto_reshard_after_forward


class FSDP2OpProvider:
    def __init__(
        self,
        params: Sequence[torch.nn.Parameter],
        parameter_ids: list[int],
        modules: list[torch.nn.Module],
        stream_comm: torch.cuda.Stream,
        stream_compute: torch.cuda.Stream,
        mp_policy_config: FSDP2MixedPrecisionPolicyConfig,
        mesh: DeviceMesh | None = None,
        shard_placement_fn: Callable[[torch.nn.Parameter], ShardPlacementFnResult]
        | None = None,
        gradient_divide_factor: float | None = None,
        intra_size: int | None = None,
        inter_size: int | None = None,
        local_world_size: int | None = None,
    ) -> None:
        if mesh is None:
            raise ValueError("FSDP2OpProvider requires a device mesh")
        if len(params) != len(parameter_ids):
            raise ValueError("FSDP2OpProvider requires one parameter ID per parameter")
        if len(parameter_ids) != len(set(parameter_ids)):
            raise ValueError("FSDP2OpProvider parameter IDs must be unique")
        parameters = module_parameters(params)
        self.parameter_ids = tuple(parameter_ids)
        self.mp_policy_config = mp_policy_config
        self.mesh = mesh
        self.topology = provider_topology(
            mesh, intra_size, inter_size, local_world_size
        )
        self.physical_resources = collective_resources(self.topology)
        self.stream_comm = stream_comm
        self.stream_compute = stream_compute

        mp_policy = mp_policy_config.get_mp_policy()
        mesh_info = FSDPMeshInfo(mesh, shard_mesh_dim=0)
        device = _get_device_from_mesh(mesh)
        self.device = device

        if not modules:
            raise ValueError("FSDP2OpProvider requires at least one module")
        if not params:
            raise ValueError("FSDP2OpProvider requires at least one parameter")
        if len(params) != len(set(params)):
            raise ValueError("FSDP2OpProvider parameters must be unique")
        reachable_params = {
            param for module in modules for param in module.parameters()
        }
        unknown_params = set(params) - reachable_params
        if unknown_params:
            raise ValueError(
                "All FSDP2OpProvider parameters must be reachable from its modules; "
                f"got {len(unknown_params)} unknown parameters"
            )

        state = DummyFSDPState()
        state.init(tuple(modules), device, mp_policy, False)

        managed_modules = _get_managed_modules(tuple(modules))
        _, buffers = _get_managed_states(managed_modules)
        _move_states_to_device(parameters, buffers, device)

        self.is_initialized = False
        self.param_group = FSDPParamGroup(
            parameters,
            tuple(modules),
            mesh_info,
            None,
            device,
            shard_placement_fn,
            mp_policy,
            OffloadPolicy(),
        )
        state._fsdp_param_groups = [self.param_group]
        if gradient_divide_factor is not None:
            self.param_group.gradient_divide_factor = gradient_divide_factor
            # PREMUL_SUM can zero BF16 gradients. On singleton shards PyTorch
            # already divides during the copy, so forcing SUM would divide twice.
            self.param_group.force_sum_reduction_for_comms = (
                mesh_info.shard_mesh_size > 1
            )
        self.state = state

        for module in modules:
            if isinstance(module, FSDPModule):
                continue
            cls = module.__class__
            new_cls = cls_to_fsdp_cls.get(cls)
            if not new_cls:
                dct = {"__deepcopy__": _unimplemented_deepcopy}
                new_cls = type(f"FSDP{cls.__name__}", (FSDPModule, cls), dct)
                cls_to_fsdp_cls[cls] = new_cls

            module.__class__ = new_cls
        self.ag_count = 0

    def lazy_init(self) -> None:
        cast("Callable[[], None]", self.param_group.lazy_init)()
        cast("Callable[[torch.device], None]", self.param_group.comm_ctx.lazy_init)(
            self.device
        )
        self.param_group.comm_ctx.all_gather_copy_in_stream = self.stream_compute
        self.param_group.comm_ctx.all_gather_stream = self.stream_comm
        self.param_group.comm_ctx.reduce_scatter_stream = self.stream_comm
        self.param_group.comm_ctx.all_reduce_stream = self.stream_comm
        self.is_initialized = True

    def all_gather(self) -> FSDPBindingTransition:
        before = snapshot_module_parameters(self.param_group)
        if not self.is_initialized:
            self.lazy_init()
        self.param_group._training_state = TrainingState.FORWARD
        try:
            self.param_group.unshard()
            self.param_group.wait_for_unshard()
        finally:
            self.param_group._training_state = TrainingState.IDLE
        return binding_transition(before, snapshot_module_parameters(self.param_group))

    def reshard(self) -> FSDPBindingTransition:
        before = snapshot_module_parameters(self.param_group)
        self.param_group.reshard()
        return binding_transition(before, snapshot_module_parameters(self.param_group))

    def prepare_reduce(self) -> None:
        return

    def validate_accumulated_gradients(
        self, gradients: tuple[FSDPGradientInput, ...]
    ) -> None:
        _validate_gradient_inputs(
            gradients,
            self.parameter_ids,
            self.param_group.fsdp_params,
            self.param_group._reduce_dtype or self.param_group._orig_dtype,
        )

    def assign_accumulated_gradients(
        self,
        gradients: tuple[FSDPGradientInput, ...],
        *,
        stream: torch.cuda.Stream,
    ) -> None:
        del stream
        gradients_by_id = _validate_gradient_inputs(
            gradients,
            self.parameter_ids,
            self.param_group.fsdp_params,
            self.param_group._reduce_dtype or self.param_group._orig_dtype,
        )
        for parameter_id, fsdp_param in zip(
            self.parameter_ids, self.param_group.fsdp_params, strict=True
        ):
            fsdp_param.unsharded_param.grad = None
            fsdp_param.unsharded_accumulated_grad = gradients_by_id[parameter_id]

    def reduce_scatter(self) -> FSDPBindingTransition:
        before = snapshot_module_parameters(self.param_group)
        self.param_group.reduce_grads = True
        with torch.cuda.stream(self.stream_compute):
            self.param_group.post_backward()
        if any(
            fsdp_param.unsharded_accumulated_grad is not None
            for fsdp_param in self.param_group.fsdp_params
        ):
            raise RuntimeError("Native FSDP2 did not consume all assigned gradients")
        return binding_transition(before, snapshot_module_parameters(self.param_group))

    def finalize_backward(self) -> None:
        cast("Callable[[], None]", self.param_group.finalize_backward)()
        for state in self.param_group.comm_ctx.reduce_scatter_states:
            if state.event is not None:
                self.param_group.device_handle.current_stream().wait_event(state.event)
        self.param_group.comm_ctx.reduce_scatter_states.clear()

    def reset_sharded_params(self) -> None:
        for fsdp_param in self.param_group.fsdp_params:
            cast("Callable[[], None]", fsdp_param.reset_sharded_param)()


def _validate_gradient_inputs(
    gradients: tuple[FSDPGradientInput, ...],
    parameter_ids: tuple[int, ...],
    fsdp_params: list[FSDPParam],
    expected_dtype: torch.dtype | None,
) -> dict[int, torch.Tensor | None]:
    gradients_by_id = validate_gradient_ids(gradients, parameter_ids)
    for parameter_id, fsdp_param in zip(parameter_ids, fsdp_params, strict=True):
        _validate_gradient_slot(
            parameter_id,
            fsdp_param,
            gradients_by_id[parameter_id],
            expected_dtype,
        )
    return gradients_by_id


def _validate_gradient_slot(
    parameter_id: int,
    fsdp_param: FSDPParam,
    gradient: torch.Tensor | None,
    expected_dtype: torch.dtype | None,
) -> None:
    if fsdp_param.unsharded_accumulated_grad is not None:
        raise RuntimeError(
            f"FSDP gradient slot {parameter_id} was not consumed by the previous Reduce"
        )
    parameter = fsdp_param.unsharded_param
    if gradient is None:
        if parameter.requires_grad:
            raise ValueError(
                f"Missing gradient for trainable FSDP parameter {parameter_id}"
            )
        return
    if gradient.shape != parameter.shape:
        raise ValueError(
            f"FSDP gradient shape mismatch for parameter {parameter_id}: "
            f"expected {parameter.shape}, got {gradient.shape}"
        )
    supported_dtypes = {parameter.dtype, expected_dtype}
    if gradient.dtype not in supported_dtypes:
        raise ValueError(
            f"FSDP gradient dtype mismatch for parameter {parameter_id}: "
            f"expected one of {supported_dtypes}, got {gradient.dtype}"
        )
    if gradient.device != parameter.device:
        raise ValueError(
            f"FSDP gradient device mismatch for parameter {parameter_id}: "
            f"expected {parameter.device}, got {gradient.device}"
        )
    if fsdp_param.is_dtensor:
        if not isinstance(gradient, torch.distributed.tensor.DTensor):
            raise ValueError(
                f"Expected DTensor gradient for FSDP parameter {parameter_id}"
            )
        if not isinstance(parameter, DTensor):
            raise ValueError(f"Expected DTensor parameter for FSDP slot {parameter_id}")
        if gradient.placements != parameter.placements:
            raise ValueError(
                f"FSDP gradient placement mismatch for parameter {parameter_id}"
            )
