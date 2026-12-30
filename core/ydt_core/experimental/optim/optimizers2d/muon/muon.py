import logging
from collections.abc import Iterable
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.tensor import DTensor, Shard
from ya_fsdp import RaggedShardDTensor

from ydt_core.experimental.optim.optimizers2d.communication_backend import (
    DistributedAllToAllCommunicationBackend,
)
from ydt_core.experimental.optim.optimizers2d.moe_aware_optimizer import (
    MoEAwareOptimizer,
)
from ydt_core.experimental.optim.optimizers2d.moe_params_wrapper import DTensorSlice
from ydt_core.experimental.optim.optimizers2d.optimizer2d_module import (
    Optimizer2dModule,
)

from .computation_backend import (
    ComputationBackend,
    ReplicatedComputationBackend,
    UnitUpdate,
)
from .computation_unit import (
    _USE_EAGER_KERNELS,
    ComputationUnit,
    MuonStepParams,
    plan_matrices,
)
from .computation_unit_list import ComputationUnitList, ParameterLayout
from .per_head import resolve_per_head_keys
from .planning import Stage, build_plan
from .utils import (
    _fused_chunk_apply,
    _fused_chunk_apply_eager,
    _fused_momentum_step,
    _fused_momentum_step_eager,
    adjust_lr_for_muon,
)

logger = logging.getLogger(__name__)
__all__ = ["Muon", "MuonStepParams"]
_MIN_MUON_PARAM_NDIM = 2


class Muon(MoEAwareOptimizer):
    def __init__(
        self,
        muon_params: Iterable[Tensor],
        *,
        model: Optimizer2dModule,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        ns_eps: float = 1e-7,
        weight_decay: float = 0.0,
        communication_backend: DistributedAllToAllCommunicationBackend,
        overlap: bool = False,
        replicated_ns: bool = False,
        per_head_param_name_regex: str | None = None,
    ) -> None:
        if replicated_ns and overlap:
            raise ValueError("Replicated Muon does not support overlap")
        params = list(muon_params)
        if not params:
            raise ValueError("Optimizer got empty parameter list")
        if any(p.ndim < _MIN_MUON_PARAM_NDIM for p in params):
            raise ValueError("Muon parameters must be at least 2D")
        self._model = model
        group = communication_backend.process_group
        self._world_size = dist.get_world_size(group) if dist.is_initialized() else 1
        self._rank = dist.get_rank(group) if dist.is_initialized() else 0
        named = {id(p): name for name, p in model.named_parameters()}
        self._param_names = {}
        for param in params:
            if id(param) not in named:
                raise KeyError("Failed to resolve parameter name for Muon parameter")
            name = named[id(param)]
            self._validate_parameter_layout(param, name, group)
            self._param_names[param] = name
        self._per_head_keys = resolve_per_head_keys(
            model, self._param_names.keys(), per_head_param_name_regex
        )
        self._communication_backend = communication_backend
        if replicated_ns:
            self._n_experts, self._expert_parallel_size = self._extract_moe_config(
                model
            )
            if self._expert_parallel_size != 1:
                raise ValueError(
                    "Replicated Muon currently requires expert parallel size 1"
                )
            self._expert_split_param_names = set()
            self._slice_params = params
        else:
            self._slice_params = self._setup_expert_parallel(params, model)
        self._param_layout: dict[Tensor, ParameterLayout] = {}
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
            "ns_eps": ns_eps,
            "weight_decay": weight_decay,
        }
        super().__init__([{"params": params, **defaults}], defaults)

        distributed = self._world_size > 1
        if distributed:
            communication_backend.validate_backend()
        for param in self._slice_params:
            local = self._get_param_update_tensor(param)
            sizes = (
                communication_backend.gather_shard_numels(
                    torch.tensor(
                        [local.numel()], device=local.device, dtype=torch.int64
                    ),
                    self._world_size,
                )
                if distributed
                else [local.numel()]
            )
            self._param_layout[param] = self._init_param_distributed_state(param, sizes)

        units = tuple(
            ComputationUnit(
                param=param,
                param_name=self._param_names[param],
                key=self._transform_key(self._param_names[param], param),
                shape=layout.global_shape,
                lr_shape=layout.lr_shape,
                flat_start=0,
                flat_end=layout.global_numel,
                cost=layout.ns_step_flops * ns_steps,
                model=model,
            )
            for param, layout in self._param_layout.items()
        )
        self.computation_units = self._make_units(
            ComputationUnitList(units, self._param_layout),
            self._world_size,
            ns_steps,
        )
        backend_type = (
            ReplicatedComputationBackend if replicated_ns else ComputationBackend
        )
        self.computation_backend = backend_type(
            communication_backend,
            rank=self._rank,
            world_size=self._world_size,
            overlap=overlap,
        )
        self.computation_backend.prepare(
            self.computation_units,
            self._get_param_update_tensor(self._slice_params[0]).device,
            groups=(
                []
                if replicated_ns
                else self._make_groups(
                    self.computation_units, self._rank, self._world_size
                )
            ),
        )
        self._planned_params = tuple(id(p) for p in params)

    def _validate_parameter_layout(
        self, param: Tensor, name: str, group: dist.ProcessGroup | None
    ) -> None:
        if isinstance(param, RaggedShardDTensor):
            return
        if not (
            isinstance(param, DTensor)
            and not self._is_expert_param_name(name)
            and param.device_mesh.ndim == 1
            and type(param.placements[0]) is Shard
            and param.placements[0].dim == 0
            and param.device_mesh.mesh.tolist()
            == dist.get_process_group_ranks(
                group if group is not None else dist.group.WORLD
            )
        ):
            raise ValueError(
                f"Unsupported {type(self).__name__} layout for {name}: expected YaFSDP "
                "or a dense Shard(0) on the optimizer process group's 1D mesh."
            )

    def _make_units(
        self, units: ComputationUnitList, world_size: int, ns_steps: int
    ) -> ComputationUnitList:
        return units

    def _make_groups(
        self, units: ComputationUnitList, rank: int, world_size: int
    ) -> list[Stage]:
        return build_plan(
            units.units,
            {param: layout.shard_sizes for param, layout in units.layouts.items()},
            rank=rank,
            world_size=world_size,
            balanced=False,
        )

    def _transform_key(self, name: str, param: Tensor) -> str:
        return self._per_head_keys.get(
            param, name.replace("_checkpoint_wrapped_module.", "") + ".G_full"
        )

    def _plan_matrices(
        self, name: str, shape: tuple[int, ...], param: Tensor
    ) -> tuple[tuple[int, int], int]:
        return plan_matrices(
            self._model, self._transform_key(name, param), shape, param.dtype
        )

    def _get_momentum_buffer(self, param: Tensor) -> Tensor:
        if isinstance(param, DTensorSlice):
            parent = param._dtensor
            parent_state = self.state[parent]
            if "momentum_buffer" not in parent_state:
                parent_state["momentum_buffer"] = torch.zeros_like(parent)
            local = self._unwrap_local_tensor(parent_state["momentum_buffer"]).reshape(
                -1
            )
            if not param.is_nonempty_data:
                return local.narrow(0, 0, 0)
            return local.narrow(
                0,
                int(param.local_data_shard_start),
                int(param.local_data_shard_end - param.local_data_shard_start),
            )
        state = self.state[param]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(param)
        return self._unwrap_local_tensor(state["momentum_buffer"])

    def _prepare_gradients(
        self, units: ComputationUnitList, step: MuonStepParams
    ) -> dict[Tensor, Tensor]:
        params = list(units.layouts)
        gradients = []
        for param in params:
            grad = self._get_grad_update_tensor(param)
            if grad is None:
                raise ValueError(f"Missing gradient for {self._param_names[param]}")
            gradients.append(grad)
        buffers = [self._get_momentum_buffer(param) for param in params]
        kernel = (
            _fused_momentum_step_eager if _USE_EAGER_KERNELS else _fused_momentum_step
        )
        prepared = kernel(buffers, gradients, step.momentum, step.nesterov)
        return {
            param: tensor.reshape(-1)
            for param, tensor in zip(params, prepared, strict=True)
        }

    def _apply_updates(self, updates: list[UnitUpdate], step: MuonStepParams) -> None:
        slices, tensors, scales = [], [], []
        flat_copies: dict[Tensor, tuple[Tensor, Tensor]] = {}
        for update in updates:
            if not update.tensor.numel():
                continue
            param = update.unit.param
            local = self._get_param_update_tensor(param)
            if local.is_contiguous():
                flat = local.view(-1)
            else:
                if param not in flat_copies:
                    flat_copies[param] = (local, local.contiguous().view(-1))
                flat = flat_copies[param][1]
            target = flat.narrow(0, update.local_offset, update.tensor.numel())
            scale = -adjust_lr_for_muon(step.lr, update.unit.lr_shape)
            slices.append(target)
            tensors.append(update.tensor.view_as(target))
            scales.append(scale)
        if slices:
            kernel = (
                _fused_chunk_apply_eager if _USE_EAGER_KERNELS else _fused_chunk_apply
            )
            kernel(slices, tensors, scales)
        for local, flat in flat_copies.values():
            local.copy_(flat.view_as(local))

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if tuple(id(p) for p in group["params"]) != self._planned_params:
                raise ValueError(
                    "Muon parameter groups changed after computation planning"
                )
            step = MuonStepParams(
                lr=group["lr"],
                weight_decay=group["weight_decay"],
                momentum=group["momentum"],
                nesterov=group["nesterov"],
                ns_steps=group["ns_steps"],
                ns_eps=group["ns_eps"],
            )
            prepared = self._prepare_gradients(self.computation_units, step)
            if step.weight_decay:
                for param in self.computation_units.layouts:
                    self._get_param_update_tensor(param).mul_(step.decay_factor)
            self.computation_backend.run(
                self.computation_units,
                prepared,
                step,
                self._apply_updates,
            )
        return loss
