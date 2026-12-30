# flake8: noqa: F722
import abc
from typing import Any

import torch
import torch.nn as nn
from jaxtyping import Float, Int32
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import Shard, distribute_module, distribute_tensor

from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_cpu_object_factory,
    pp_func_factory,
)
from ydt_core.fp8.tensor import FP8BlockwiseTensor


def shard_experts(module: nn.Module, device_mesh: DeviceMesh) -> nn.Module:
    def partition_fn(name: str, mod: nn.Module, device_mesh: DeviceMesh) -> None:
        del name
        for param_name, param in mod.named_parameters(recurse=False):
            dist_param = nn.Parameter(
                distribute_tensor(param, device_mesh, [Shard(0)]),
                requires_grad=param.requires_grad,
            )
            mod.register_parameter(param_name, dist_param)

    return distribute_module(
        module,
        device_mesh,
        partition_fn=partition_fn,
    )


class ExpertTokenDispatcher(abc.ABC):
    @abc.abstractmethod
    def begin_dispatch(
        self,
        x: Float[torch.Tensor, "t d"] | FP8BlockwiseTensor,
        top_k_expert_scores: Float[torch.Tensor, "t top_k"],
        top_k_expert_indices: Int32[torch.Tensor, "t top_k"],
        device_mesh: DeviceMesh | None,
    ) -> tuple[
        Float[torch.Tensor, "t d"] | FP8BlockwiseTensor,
        Float[torch.Tensor, "t top_k"],
        Int32[torch.Tensor, "t top_k"],
    ]: ...

    @abc.abstractmethod
    def finish_dispatch(
        self,
        dispatch_state: tuple[
            Float[torch.Tensor, "t d"] | FP8BlockwiseTensor,
            Float[torch.Tensor, "t top_k"],
            Int32[torch.Tensor, "t top_k"],
        ],
    ) -> tuple[
        tuple[
            Float[torch.Tensor, "t d"] | FP8BlockwiseTensor,
            Float[torch.Tensor, "t top_k"],
            Int32[torch.Tensor, "t top_k"] | None,
            Int32[torch.Tensor, " num_experts"],
            int | None,
            Float[torch.Tensor, ""] | None,
        ],
        Any,
    ]: ...

    @abc.abstractmethod
    def combine(
        self,
        output: Float[torch.Tensor, "t_times_ep d"],
        device_mesh: DeviceMesh | None,
        combine_ctx: Any,
    ) -> Float[torch.Tensor, "t_times_ep//{self.ep_degree} d"]: ...


@pp_cpu_object_factory(object_tag="identity_token_dispatcher")
class IdentityTokenDispatcher(ExpertTokenDispatcher):
    def __init__(self, num_experts: int) -> None:
        self.num_experts = num_experts

    def begin_dispatch(
        self,
        x: Float[torch.Tensor, "t d"] | FP8BlockwiseTensor,
        top_k_expert_scores: Float[torch.Tensor, "t top_k"],
        top_k_expert_indices: Int32[torch.Tensor, "t top_k"],
        device_mesh: DeviceMesh | None,
    ) -> tuple[
        Float[torch.Tensor, "t d"] | FP8BlockwiseTensor,
        Float[torch.Tensor, "t top_k"],
        Int32[torch.Tensor, "t top_k"],
    ]:
        return (
            x,
            top_k_expert_scores,
            top_k_expert_indices,
        )

    @pp_func_factory("GPU", "dispatch_compute")
    def _compute_num_tokens_per_expert(
        self,
        top_k_expert_indices: Int32[torch.Tensor, "t top_k"],
    ) -> Int32[torch.Tensor, " num_experts"]:
        # No expert parallelism: tokens stay local, so the per-expert counts are
        # just the histogram of the routed indices (same value the router
        # computed; recomputed here to keep the dispatcher interface uniform).
        return torch.histc(
            top_k_expert_indices.view(-1),
            bins=self.num_experts,
            min=0,
            max=self.num_experts - 1,
        )

    def finish_dispatch(
        self,
        dispatch_state: tuple[
            Float[torch.Tensor, "t d"] | FP8BlockwiseTensor,
            Float[torch.Tensor, "t top_k"],
            Int32[torch.Tensor, "t top_k"],
        ],
    ) -> tuple[
        tuple[
            Float[torch.Tensor, "t d"] | FP8BlockwiseTensor,
            Float[torch.Tensor, "t top_k"],
            Int32[torch.Tensor, "t top_k"] | None,
            Int32[torch.Tensor, " num_experts"],
            int | None,
            Float[torch.Tensor, ""] | None,
        ],
        Any,
    ]:
        x, top_k_expert_scores, top_k_expert_indices = dispatch_state
        num_tokens_per_expert = self._compute_num_tokens_per_expert(
            top_k_expert_indices
        )
        return (
            (
                x,
                top_k_expert_scores,
                top_k_expert_indices,
                num_tokens_per_expert,
                None,
                None,
            ),
            None,
        )

    def combine(
        self,
        output: Float[torch.Tensor, "t d"],
        device_mesh: DeviceMesh | None,
        combine_ctx: Any,
    ) -> Float[torch.Tensor, "t d"]:
        return output
