import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard
from ya_fsdp._common import FSDPMeshInfo, TrainingState
from ya_fsdp._init import (
    _get_device_from_mesh,
    _get_post_forward_mesh_info,
    _move_states_to_device,
)
from ya_fsdp._param import YaFSDPParam
from ya_fsdp._param_group import YaFSDPBufferContext, YaFSDPParamGroup
from ya_fsdp._state import get_buffer_ctx2ctx_using_param_groups_map
from yccl import Handle

from ydt_core.distributed.fsdp import YaFSDPMixedPrecisionPolicyConfig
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


class YaFSDPOpProvider:
    def __init__(
        self,
        params: Sequence[torch.nn.Parameter],
        parameter_ids: list[int],
        modules: list[torch.nn.Module],
        stream_comm: torch.cuda.Stream,
        stream_compute: torch.cuda.Stream,
        mp_policy_config: YaFSDPMixedPrecisionPolicyConfig,
        mesh: DeviceMesh | None = None,
        shard_placement_fn: Callable[[torch.nn.Parameter], Shard | None] | None = None,
        yccl_handle: Handle | None = None,
        gradient_divide_factor: float | None = None,
        reshard_after_forward: bool | None = None,
        intra_size: int | None = None,
        inter_size: int | None = None,
        local_world_size: int | None = None,
    ) -> None:
        if mesh is None:
            raise ValueError("YaFSDPOpProvider requires a device mesh")
        if len(params) != len(parameter_ids):
            raise ValueError("YaFSDPOpProvider requires one parameter ID per parameter")
        if len(parameter_ids) != len(set(parameter_ids)):
            raise ValueError("YaFSDPOpProvider parameter IDs must be unique")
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
        if not modules:
            raise ValueError("YaFSDPOpProvider requires at least one module")
        if not params:
            raise ValueError("YaFSDPOpProvider requires at least one parameter")
        if len(params) != len(set(params)):
            raise ValueError("YaFSDPOpProvider parameters must be unique")
        reachable_params = {
            param for module in modules for param in module.parameters()
        }
        unknown_params = set(params) - reachable_params
        if unknown_params:
            raise ValueError(
                "All YaFSDPOpProvider parameters must be reachable from its modules; "
                f"got {len(unknown_params)} unknown parameters"
            )
        self.yccl_handle = yccl_handle
        device = _get_device_from_mesh(mesh)
        self.device = device

        self.is_initialized = False
        self.param_group = self._create_param_group(
            parameters, modules, mesh, device, reshard_after_forward
        )

        if gradient_divide_factor is not None:
            self.param_group.gradient_divide_factor = gradient_divide_factor

        self.buffer_size_bytes_params = sum(
            numel
            * (self.param_group.param_dtype or self.param_group.orig_dtype).itemsize
            for all_gather_dtype, numel in self.param_group.padded_unsharded_param_numel.items()
        )

        self.buffer_size_bytes_grads = sum(
            numel
            * (
                self.param_group.reduce_dtype
                or self.param_group.param_dtype
                or self.param_group.orig_dtype
            ).itemsize
            for numel in self.param_group.padded_unsharded_param_numel.values()
        )

    @property
    def fsdp_size(self) -> int:
        return self.mesh.size()

    def _create_param_group(
        self,
        parameters: list[torch.nn.Parameter],
        modules: list[torch.nn.Module],
        mesh: DeviceMesh,
        device: torch.device,
        reshard_after_forward: bool | None,
    ) -> Any:
        mesh_info = FSDPMeshInfo(mesh, shard_mesh_dim=0)
        post_forward_mesh_info = _get_post_forward_mesh_info(
            reshard_after_forward if reshard_after_forward is not None else True,
            mesh_info,
        )
        buffers = list(
            dict.fromkeys(buffer for module in modules for buffer in module.buffers())
        )
        _move_states_to_device(parameters, buffers, device)
        self.shard_alignment = 64
        return YaFSDPParamGroup(
            parameters,
            tuple(modules),
            mesh_info,
            post_forward_mesh_info,
            device,
            self.mp_policy_config.get_mp_policy(),
            shard_alignment=self.shard_alignment,
        )

    def lazy_init(self) -> None:
        all_gather_dtypes = self.param_group.padded_unsharded_param_numel.keys()
        assert len(all_gather_dtypes) == 1, (
            "All FSDP groups in the same data buffer must have the same dtype"
        )
        dtype = next(iter(all_gather_dtypes))
        if not hasattr(self.param_group.data_buffer_ctx, "buffers"):
            self.param_group.data_buffer_ctx.lazy_init(
                {dtype: self.buffer_size_bytes_params},
                self.device,
                {dtype: self.yccl_handle},
            )
        grad_buffer_ctx = self.param_group.grad_buffer_ctx
        if grad_buffer_ctx is not None and not hasattr(grad_buffer_ctx, "buffers"):
            grad_buffer_ctx.lazy_init(
                {dtype: self.buffer_size_bytes_grads},
                self.device,
                {dtype: self.yccl_handle},
            )
        self.param_group.lazy_init()
        if (
            self.yccl_handle is not None
            or self.param_group.gradient_divide_factor is not None
        ):
            # Custom divisors must not use NCCL premul_sum, which can return
            # zeros for BF16 gradients. Apply the divisor after a SUM instead.
            self.param_group.force_sum_reduction_for_comms = True
        self.param_group.comm_ctx.lazy_init(self.device)
        self.param_group.comm_ctx.all_gather_stream = self.stream_comm
        self.param_group.comm_ctx.reduce_scatter_stream = self.stream_comm
        self.is_initialized = True

    def all_gather(self) -> FSDPBindingTransition:
        before = snapshot_module_parameters(self.param_group)
        if not self.is_initialized:
            self.lazy_init()
        self.param_group._training_state = TrainingState.FORWARD
        self.param_group.unshard()
        self.param_group.wait_for_unshard()
        self.param_group._training_state = TrainingState.IDLE
        return binding_transition(before, snapshot_module_parameters(self.param_group))

    def reshard(self) -> FSDPBindingTransition:
        before = snapshot_module_parameters(self.param_group)
        self.param_group.reshard()
        self._release_unsharded_scales()
        return binding_transition(before, snapshot_module_parameters(self.param_group))

    def _release_unsharded_scales(self) -> None:
        for fsdp_param in self.param_group.fsdp_params:
            unsharded_param: torch.Tensor = fsdp_param.unsharded_param
            if isinstance(unsharded_param, DTensor):
                unsharded_param = unsharded_param._local_tensor
            scale = getattr(unsharded_param, "_scale", None)
            if isinstance(scale, torch.Tensor):
                scale.data = torch.empty(0, dtype=scale.dtype, device=scale.device)

    def reset_sharded_params(self) -> None:
        """Copy post-to_empty initialized local shards into YaFSDP storage."""
        for fsdp_param in self.param_group.fsdp_params:
            fsdp_param.reset_sharded_param()

    def prepare_reduce(self) -> None:
        with torch.cuda.stream(self.stream_compute):
            if (grad_buffer_ctx := self.param_group.grad_buffer_ctx) is not None:
                if (
                    owner := grad_buffer_ctx.owner
                ) is not None and owner is not self.param_group:
                    raise RuntimeError(
                        f"{self.param_group} tried to acquire its gradient buffer, but it is in use by {owner}."
                    )
                if (release_event := grad_buffer_ctx.release_event) is not None:
                    self.param_group.device_handle.current_stream().wait_event(
                        release_event
                    )
                    grad_buffer_ctx.release_event = None
                grad_buffer_ctx.owner = self.param_group

    def validate_accumulated_gradients(
        self, gradients: tuple[FSDPGradientInput, ...]
    ) -> None:
        self._validate_gradient_inputs(gradients)

    def assign_accumulated_gradients(
        self,
        gradients: tuple[FSDPGradientInput, ...],
        *,
        stream: torch.cuda.Stream,
    ) -> None:
        gradients_by_id = self._validate_gradient_inputs(gradients)
        destinations = []
        sources = []
        for parameter_id, fsdp_param in zip(
            self.parameter_ids, self.param_group.fsdp_params, strict=True
        ):
            gradient = gradients_by_id[parameter_id]
            if gradient is None:
                continue
            destination = fsdp_param._unsharded_accumulated_grad
            if destination is None:
                raise RuntimeError(
                    f"FSDP gradient buffer {parameter_id} is not initialized"
                )
            destinations.append(destination)
            sources.append(self._get_grad_inner_tensor(fsdp_param, gradient))
        with torch.cuda.stream(self.stream_compute):
            if destinations:
                torch._foreach_copy_(destinations, sources)
        for parameter_id, fsdp_param in zip(
            self.parameter_ids, self.param_group.fsdp_params, strict=True
        ):
            if gradients_by_id[parameter_id] is not None:
                fsdp_param.unsharded_param.grad = None
                fsdp_param.unsharded_accumulated_grad = (
                    fsdp_param._unsharded_accumulated_grad
                )

    def _validate_gradient_inputs(
        self, gradients: tuple[FSDPGradientInput, ...]
    ) -> dict[int, torch.Tensor | None]:
        gradients_by_id = validate_gradient_ids(gradients, self.parameter_ids)
        expected_dtype = (
            self.param_group.reduce_dtype
            or self.param_group.param_dtype
            or self.param_group.orig_dtype
        )
        for parameter_id, fsdp_param in zip(
            self.parameter_ids, self.param_group.fsdp_params, strict=True
        ):
            if fsdp_param.unsharded_accumulated_grad is not None:
                raise RuntimeError(
                    f"FSDP gradient slot {parameter_id} was not consumed by the previous Reduce"
                )
            gradient = gradients_by_id[parameter_id]
            parameter = fsdp_param.unsharded_param
            if gradient is None:
                if parameter.requires_grad:
                    raise ValueError(
                        f"Missing gradient for trainable FSDP parameter {parameter_id}"
                    )
                continue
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
            self._validate_gradient_layout(parameter_id, fsdp_param, gradient)
        return gradients_by_id

    @staticmethod
    def _validate_gradient_layout(
        parameter_id: int, fsdp_param: YaFSDPParam, gradient: torch.Tensor
    ) -> None:
        if isinstance(
            gradient,
            torch.distributed._functional_collectives.AsyncCollectiveTensor,
        ):
            gradient = gradient.wait()
        if not fsdp_param.is_dtensor:
            if isinstance(gradient, DTensor):
                raise ValueError(
                    f"Unexpected DTensor gradient for FSDP parameter {parameter_id}"
                )
            return
        if not isinstance(gradient, DTensor):
            raise ValueError(
                f"Expected DTensor gradient for FSDP parameter {parameter_id}"
            )
        if gradient.device_mesh != fsdp_param._tp_spec.mesh:
            raise ValueError(
                f"FSDP gradient mesh mismatch for parameter {parameter_id}"
            )
        if gradient.placements != fsdp_param._tp_spec.placements:
            raise ValueError(
                f"FSDP gradient placement mismatch for parameter {parameter_id}"
            )

    @staticmethod
    def _get_grad_inner_tensor(
        fsdp_param: YaFSDPParam, gradient: torch.Tensor
    ) -> torch.Tensor:
        if fsdp_param.is_dtensor:
            if isinstance(
                gradient,
                torch.distributed._functional_collectives.AsyncCollectiveTensor,
            ):
                gradient = gradient.wait()
            if not isinstance(gradient, DTensor):
                raise ValueError(f"Expected DTensor gradient, got {type(gradient)}")
            gradient = gradient._local_tensor
        return gradient

    def reduce_scatter(self) -> FSDPBindingTransition:
        before = snapshot_module_parameters(self.param_group)
        self.param_group.reduce_grads = True
        with torch.cuda.stream(self.stream_compute):
            self.param_group.post_backward()
        self._release_unsharded_scales()
        return binding_transition(before, snapshot_module_parameters(self.param_group))

    def finalize_backward(self) -> None:
        self.param_group.finalize_backward()
        if self.yccl_handle is not None:
            self.yccl_handle.process_profiling_events()


def init_shared_state(
    fsdp_op_providers: dict[str, YaFSDPOpProvider],
    device: torch.device,
    fsdp_group_to_data_buffer_ctx_idx: dict[str, str] | None = None,
    fsdp_group_to_grad_buffer_ctx_idx: dict[str, str] | None = None,
    data_buffers: dict[str, int] | None = None,
    grad_buffers: dict[str, int] | None = None,
    yccl_handle: Handle | None = None,
    process_group_to_yccl_handle: dict[torch.distributed.ProcessGroup, Handle | None]
    | None = None,
    num_data_buffers_per_process_group: int = 2,
) -> None:
    if (
        fsdp_group_to_data_buffer_ctx_idx is not None
        and fsdp_group_to_grad_buffer_ctx_idx is not None
    ):
        if data_buffers is None or grad_buffers is None:
            raise ValueError(
                "Scheduled FSDP buffers require data and gradient buffer sizes"
            )
        _init_shared_state_from_schedule(
            fsdp_op_providers,
            device,
            fsdp_group_to_data_buffer_ctx_idx,
            fsdp_group_to_grad_buffer_ctx_idx,
            data_buffers,
            grad_buffers,
            yccl_handle,
            process_group_to_yccl_handle,
        )
    else:
        param_groups = [provider.param_group for provider in fsdp_op_providers.values()]
        _init_shared_state(
            allow_no_grad_reduce=False,
            yccl_handle=yccl_handle,
            process_group_to_yccl_handle=process_group_to_yccl_handle,
            param_groups=param_groups,
            device=device,
            num_data_buffers_per_process_group=num_data_buffers_per_process_group,
        )


def enforce_divisibility(n: int, divider: int) -> int:
    if n % divider == 0:
        return n
    return n + (divider - n % divider)


def _alias_buffer_dtypes(
    buffer: YaFSDPBufferContext,
    primary_dtype: torch.dtype | None,
    dtypes: set[torch.dtype | None],
) -> None:
    for dtype in dtypes - {primary_dtype}:
        buffer.buffers[dtype] = buffer.buffers[primary_dtype]
        buffer.yccl_handles[dtype] = buffer.yccl_handles[primary_dtype]


def _init_shared_state_from_schedule(
    fsdp_op_providers: dict[str, YaFSDPOpProvider],
    device: torch.device,
    fsdp_group_to_data_buffer_ctx_idx: dict[str, str],
    fsdp_group_to_grad_buffer_ctx_idx: dict[str, str],
    data_buffers: dict[str, int],
    grad_buffers: dict[str, int],
    yccl_handle: Handle | None = None,
    process_group_to_yccl_handle: dict[torch.distributed.ProcessGroup, Handle | None]
    | None = None,
) -> None:
    buffer_id_to_buffer_ctx = {}
    grad_buffer_id_to_buffer_ctx = {}
    buffer_id_to_fsdp_group_id = defaultdict(list)
    grad_buffer_id_to_fsdp_group_id = defaultdict(list)
    # Reverse mapping
    for fsdp_group_id, data_buffer_ctx_idx in fsdp_group_to_data_buffer_ctx_idx.items():
        buffer_id_to_fsdp_group_id[data_buffer_ctx_idx].append(fsdp_group_id)
    for fsdp_group_id, grad_buffer_ctx_idx in fsdp_group_to_grad_buffer_ctx_idx.items():
        grad_buffer_id_to_fsdp_group_id[grad_buffer_ctx_idx].append(fsdp_group_id)

    # Initialize buffers
    for buffer_id in data_buffers.keys():
        buffer_id_to_buffer_ctx[buffer_id] = YaFSDPBufferContext(
            YaFSDPBufferContext.BufferType.ALL_GATHER
        )
    for buffer_id in grad_buffers.keys():
        grad_buffer_id_to_buffer_ctx[buffer_id] = YaFSDPBufferContext(
            YaFSDPBufferContext.BufferType.REDUCE_SCATTER
        )

    # Assign buffers to FSDP groups and validate meshes
    for buffer_id, fsdp_group_ids in buffer_id_to_fsdp_group_id.items():
        process_groups = set()
        all_gather_dtypes: set[torch.dtype | None] = set()
        buffer = buffer_id_to_buffer_ctx[buffer_id]
        buffer_size_in_bytes = data_buffers[buffer_id]
        for fsdp_group_id in fsdp_group_ids:
            param_group = fsdp_op_providers[fsdp_group_id].param_group
            param_group.data_buffer_ctx = buffer
            process_groups.add(param_group.mesh_info.shard_process_group)
            all_gather_dtypes.update(param_group.padded_unsharded_param_numel.keys())
        assert len(process_groups) == 1, (
            "All FSDP groups in the same data buffer must have the same PG"
        )
        assert len(all_gather_dtypes) == 1, (
            "All FSDP groups in the same data buffer must have the same dtype"
        )
        shard_process_group = next(iter(process_groups))
        if process_group_to_yccl_handle is not None:
            yccl_handle = process_group_to_yccl_handle[shard_process_group]
        itemsize = (
            param_group.mp_policy.param_dtype.itemsize
            if param_group.mp_policy.param_dtype is not None
            else 4
        )
        divider = math.lcm(
            *(
                fsdp_op_providers[group].fsdp_size
                * fsdp_op_providers[group].shard_alignment
                * itemsize
                for group in fsdp_group_ids
            )
        )
        buffer_size_in_bytes = enforce_divisibility(buffer_size_in_bytes, divider)
        dtype = next(iter(all_gather_dtypes))
        buffer.lazy_init({dtype: buffer_size_in_bytes}, device, {dtype: yccl_handle})

    for buffer_id, fsdp_group_ids in grad_buffer_id_to_fsdp_group_id.items():
        process_groups = set()
        all_gather_dtypes = set()
        reduce_dtypes = set()
        grad_buffer = grad_buffer_id_to_buffer_ctx[buffer_id]
        buffer_size_in_bytes = grad_buffers[buffer_id]
        for fsdp_group_id in fsdp_group_ids:
            provider = fsdp_op_providers[fsdp_group_id]
            # A schedule sized for BF16 may run with FP32 gradient reduction.
            buffer_size_in_bytes = max(
                buffer_size_in_bytes, provider.buffer_size_bytes_grads
            )
            param_group = provider.param_group
            param_group.grad_buffer_ctx = grad_buffer
            process_groups.add(param_group.mesh_info.shard_process_group)
            all_gather_dtypes.update(param_group.padded_unsharded_param_numel.keys())
            reduce_dtypes.add(
                param_group.mp_policy.reduce_dtype
                or param_group.mp_policy.param_dtype
                or param_group.orig_dtype
            )
        assert len(process_groups) == 1, (
            "All FSDP groups in the same grad buffer must have the same PG"
        )
        assert len(reduce_dtypes) == 1, (
            "All FSDP groups in the same grad buffer must have the same reduce dtype"
        )
        shard_process_group = next(iter(process_groups))
        if process_group_to_yccl_handle is not None:
            yccl_handle = process_group_to_yccl_handle[shard_process_group]
        itemsize = next(iter(reduce_dtypes)).itemsize
        divider = math.lcm(
            *(
                fsdp_op_providers[group].fsdp_size
                * fsdp_op_providers[group].shard_alignment
                * itemsize
                for group in fsdp_group_ids
            )
        )
        buffer_size_in_bytes = enforce_divisibility(buffer_size_in_bytes, divider)
        dtype = next(iter(all_gather_dtypes))
        grad_buffer.lazy_init(
            {dtype: buffer_size_in_bytes}, device, {dtype: yccl_handle}
        )
        _alias_buffer_dtypes(grad_buffer, dtype, all_gather_dtypes)


def _init_shared_state(
    allow_no_grad_reduce: bool,
    yccl_handle: Handle | None,
    process_group_to_yccl_handle: dict[torch.distributed.ProcessGroup, Handle | None]
    | None,
    param_groups: list[YaFSDPParamGroup],
    device: torch.device,
    param_group_to_data_buffer_ctx_idx: dict[YaFSDPParamGroup, int] | None = None,
    param_group_to_grad_buffer_ctx_idx: dict[YaFSDPParamGroup, int] | None = None,
    data_buffer_ctx_idx_to_yccl_handle: dict[int, Handle | None] | None = None,
    grad_buffer_ctx_idx_to_yccl_handle: dict[int, Handle | None] | None = None,
    num_data_buffers_per_process_group: int = 2,
) -> None:
    no_reshard_after_forward = all(
        not param_group.reshard_after_forward for param_group in param_groups
    )
    data_buffer_ctx2ctx_using_param_groups, data_buffer_ctx2yccl_handle = (
        get_buffer_ctx2ctx_using_param_groups_map(
            param_groups,
            "data_buffer_ctx",
            (None if no_reshard_after_forward else num_data_buffers_per_process_group),
            yccl_handle,
            process_group_to_yccl_handle,
            param_group_to_data_buffer_ctx_idx,
            data_buffer_ctx_idx_to_yccl_handle,
        )
    )
    grad_buffer_ctx2ctx_using_param_groups, grad_buffer_ctx2yccl_handle = (
        get_buffer_ctx2ctx_using_param_groups_map(
            [
                param_group
                for param_group in param_groups
                if param_group.grad_buffer_ctx is not None
            ],
            "grad_buffer_ctx",
            None if allow_no_grad_reduce else 1,
            yccl_handle,
            process_group_to_yccl_handle,
            param_group_to_grad_buffer_ctx_idx,
            grad_buffer_ctx_idx_to_yccl_handle,
        )
    )

    for (
        data_buffer_ctx,
        ctx_using_param_groups,
    ) in data_buffer_ctx2ctx_using_param_groups.items():
        all_gather_dtypes = {
            dtype
            for param_group in ctx_using_param_groups
            for dtype in param_group.padded_unsharded_param_numel
        }
        default_handle = data_buffer_ctx2yccl_handle[data_buffer_ctx]
        data_buffer_ctx.lazy_init(
            {
                dtype: max(
                    param_group.padded_unsharded_param_numel.get(dtype, 0)
                    * (
                        dtype or param_group.param_dtype or param_group.orig_dtype
                    ).itemsize
                    for param_group in ctx_using_param_groups
                )
                for dtype in all_gather_dtypes
            },
            device,
            yccl_handles=dict.fromkeys(all_gather_dtypes, default_handle),
        )
        for param_group in ctx_using_param_groups:
            param_group.data_buffer_ctx = data_buffer_ctx
    for (
        grad_buffer_ctx,
        ctx_using_param_groups,
    ) in grad_buffer_ctx2ctx_using_param_groups.items():
        all_gather_dtypes = {
            dtype
            for param_group in ctx_using_param_groups
            for dtype in param_group.padded_unsharded_param_numel
        }
        default_handle = grad_buffer_ctx2yccl_handle[grad_buffer_ctx]
        grad_buffer_ctx.lazy_init(
            {
                dtype: max(
                    param_group.padded_unsharded_param_numel.get(dtype, 0)
                    * (
                        param_group.reduce_dtype
                        or param_group.param_dtype
                        or param_group.orig_dtype
                    ).itemsize
                    for param_group in ctx_using_param_groups
                )
                for dtype in all_gather_dtypes
            },
            device,
            yccl_handles=dict.fromkeys(all_gather_dtypes, default_handle),
        )
        for param_group in ctx_using_param_groups:
            param_group.grad_buffer_ctx = grad_buffer_ctx
