import abc
import logging

import torch.nn as nn
from torch import Tensor

from .communication_backend import DistributedAllToAllCommunicationBackend
from .moe_params_wrapper import DTensorSlice
from .muon.computation_unit_list import ParameterLayout
from .pipeline_base import DistributedAllToAllOptimizer
from .utils import (
    get_experts_presplit,
    split_hierarchical_matrices,
)

_log = logging.getLogger(__name__)

_EXPERT_PARAM_NDIM_3D = 3
_EXPERT_PARAM_NDIM_2D = 2


class MoEAwareOptimizer(DistributedAllToAllOptimizer, abc.ABC):
    _n_experts: int
    _expert_parallel_size: int
    _expert_split_param_names: set[str]
    _world_size: int
    _rank: int
    _communication_backend: DistributedAllToAllCommunicationBackend
    _param_layout: dict[Tensor, ParameterLayout]
    _param_names: dict[Tensor, str]

    def _setup_expert_parallel(
        self, params_list: list[Tensor], model: nn.Module | None
    ) -> list[Tensor]:
        self._expert_split_param_names: set[str] = set()
        n_experts, ep_size = self._extract_moe_config(model)
        self._n_experts = n_experts
        self._expert_parallel_size = ep_size

        if (
            n_experts > 1
            and self._world_size > 1
            and all(hasattr(p, "_local_tensor") for p in params_list)
        ):
            return self._create_moe_param_wrappers(params_list, model)
        return params_list

    @staticmethod
    def _extract_moe_config(model: nn.Module | None) -> tuple[int, int]:
        if model is None:
            return 0, 1

        n_experts = 0
        ep_size = 1

        for module in model.modules():
            moe_cfg = getattr(module, "config", None)
            num = getattr(moe_cfg, "num_experts", None)
            if num is not None and num > 0:
                n_experts = num
                ep_mesh = getattr(module, "ep_mesh", None)
                if ep_mesh is not None:
                    ep_size = ep_mesh.size()
                break

        return n_experts, ep_size

    @staticmethod
    def _is_expert_param_name(pname: str) -> bool:
        return (
            "feed_forward.experts" in pname or "mlp.experts" in pname
        ) and "shared_expert" not in pname

    def _is_expert_split_param(self, param_name: str) -> bool:
        return param_name in self._expert_split_param_names

    def _create_moe_param_wrappers(
        self, params_list: list[Tensor], model: nn.Module | None
    ) -> list[Tensor]:
        expert_params: list[Tensor] = []
        other_params: list[Tensor] = []
        for p in params_list:
            pname = self._param_names[p]
            if self._is_expert_param_name(pname):
                expert_params.append(p)
            else:
                other_params.append(p)

        if len(expert_params) == 0:
            return params_list

        presplit, sliced_slot_count = get_experts_presplit(
            self._n_experts, len(expert_params), self._expert_parallel_size
        )
        total_params = sliced_slot_count + len(other_params)
        need_to_add = (
            (self._world_size - (total_params % self._world_size))
            if total_params % self._world_size
            else 0
        )
        experts_split_size, _ = split_hierarchical_matrices(presplit, need_to_add)

        expert_names_sliced = [self._param_names[p] for p in expert_params]
        experts_split_rule: dict[str, list[int]] = {}
        for msplits, mname in zip(
            experts_split_size, expert_names_sliced, strict=False
        ):
            experts_split_rule[mname] = msplits
            assert sum(msplits) == self._n_experts

        new_params: list[Tensor] = []

        for p in params_list:
            pname = self._param_names[p]

            if pname in experts_split_rule:
                # Expert tensors are expected to be [num_experts, m, n].
                # The first dim indexes experts; matrix shape per expert is (m, n).
                if p.ndim == _EXPERT_PARAM_NDIM_3D:
                    expert_h = p.shape[1]
                    expert_d = p.shape[2]
                elif p.ndim == _EXPERT_PARAM_NDIM_2D:
                    # Backward-compatible fallback for legacy flattened expert params.
                    experts_per_ep = self._n_experts // self._expert_parallel_size
                    expert_h = p.shape[0] // experts_per_ep
                    expert_d = p.shape[1]
                else:
                    raise ValueError(
                        f"Unexpected expert param rank for {pname}: {p.ndim}. "
                        "Expected 2D or 3D tensor."
                    )
                expert_shape = (expert_h, expert_d)

                for sp_idx in range(len(experts_split_rule[pname])):
                    p_new = DTensorSlice(
                        dtensor=p,
                        ep_size=self._expert_parallel_size,
                        sp_idx=sp_idx,
                        expert_shape=expert_shape,
                        sp_split=experts_split_rule[pname],
                    )
                    new_name = f"{pname}.{sp_idx}"
                    self._param_names[p_new] = new_name
                    self._expert_split_param_names.add(new_name)
                    new_params.append(p_new)

            else:
                new_params.append(p)

        return new_params

    @staticmethod
    def _unwrap_local_tensor(tensor: Tensor) -> Tensor:
        if hasattr(tensor, "_local_tensor"):
            tensor = tensor._local_tensor

        if hasattr(tensor, "_tensor"):
            tensor = tensor._tensor

        return tensor

    def _get_param_update_tensor(self, p: Tensor) -> Tensor:
        if hasattr(p, "_local_tensor"):
            return self._unwrap_local_tensor(p)
        return p.data

    def _get_grad_update_tensor(self, p: Tensor) -> Tensor | None:
        if p.grad is None:
            return None
        return self._unwrap_local_tensor(p.grad)

    @abc.abstractmethod
    def _plan_matrices(
        self, name: str, shape: tuple[int, ...], param: Tensor
    ) -> tuple[tuple[int, int], int]:
        raise NotImplementedError

    def _init_param_distributed_state(
        self, p: Tensor, shard_sizes: list[int]
    ) -> ParameterLayout:
        pname = self._param_names[p]
        if isinstance(p, DTensorSlice):
            shape = tuple(p.expert_shape)
            numel = p.global_numel
            base_name = pname.rsplit(".", 1)[0]
            lr_shape, _ = self._plan_matrices(
                base_name, tuple(p._dtensor.shape), p._dtensor
            )
            _, step_flops = self._plan_matrices(pname, shape, p._dtensor)
        else:
            shape = tuple(p.shape)
            numel = p.numel()
            lr_shape, step_flops = self._plan_matrices(pname, shape, p)
        gathered_numel = sum(shard_sizes)
        if gathered_numel != numel:
            raise ValueError(
                f"Muon received {gathered_numel} elements in the gathered shards for "
                f"`{pname}`, expected {numel}. Each element must belong to exactly one rank."
            )
        return ParameterLayout(shape, numel, tuple(shard_sizes), lr_shape, step_flops)
