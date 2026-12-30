# flake8: noqa: F722
from typing import cast

import torch
from deep_ep.hybrid_ep_buffer import indices_to_map  # type: ignore[import-untyped]
from jaxtyping import Float, Int32
from torch.distributed.device_mesh import DeviceMesh

from ydt_core.distributed.expert_parallel import EPConfig, HybridEPConfig
from ydt_core.distributed.expert_parallel._base import ExpertTokenDispatcher
from ydt_core.fp8.tensor import FP8BlockwiseTensor
from ydt_core.nn.modules.moe.experts import MoEMLPConfig

from ._kernels import hybrid_ep_combine, hybrid_ep_dispatch

indices_to_map = torch.compile(indices_to_map)


class HybridTokenDispatcher(ExpertTokenDispatcher):
    def __init__(
        self, ep_config: EPConfig, moe_config: MoEMLPConfig, ep_mesh: DeviceMesh
    ) -> None:
        super().__init__()
        self.ep_degree = ep_config.degree
        self.token_drop_capacity_factor = ep_config.token_drop_capacity_factor
        assert isinstance(ep_config.ep_impl, HybridEPConfig), (
            "HybridTokenDispatcher requires HybridEPConfig"
        )
        self.num_sms = ep_config.ep_impl.num_sms
        self.num_experts = moe_config.num_experts
        self.top_k = moe_config.top_k

        assert self.num_experts % self.ep_degree == 0, (
            "Number of experts must be divisible by EP degree."
        )

        self.num_local_experts = self.num_experts // self.ep_degree

    def begin_dispatch(  # type: ignore[override]
        self,
        x: Float[torch.Tensor, "t d"] | FP8BlockwiseTensor,
        top_k_expert_scores: Float[torch.Tensor, "t {self.top_k}"],
        top_k_expert_indices: Int32[torch.Tensor, "t {self.top_k}"],
        device_mesh: DeviceMesh,
    ) -> tuple[
        Float[torch.Tensor, "num_permuted_tokens d"] | FP8BlockwiseTensor,
        Float[torch.Tensor, " num_permuted_tokens"],
        None,
        Int32[torch.Tensor, " {self.num_local_experts}"],
        int | None,
        Float[torch.Tensor, ""] | None,
    ]:
        ep_group = device_mesh.get_group()

        if isinstance(x, FP8BlockwiseTensor):
            raise NotImplementedError("FP8 + hybrid_ep is not supported yet")

        token_drop_threshold = int(
            x.shape[0]
            * self.top_k
            * (
                self.token_drop_capacity_factor
                if self.token_drop_capacity_factor is not None
                else self.ep_degree
            )
        )

        routing_map, probs = indices_to_map(
            top_k_expert_indices, top_k_expert_scores, x.shape[0], self.num_experts
        )

        x, probs, _, num_tokens_per_expert, handle = hybrid_ep_dispatch(
            x=x,
            routing_map=routing_map,
            probs=probs,
            group=ep_group,
            num_local_experts=self.num_local_experts,
            num_permuted_tokens=token_drop_threshold,
            num_sms=self.num_sms,
        )
        self.handle = handle

        return (
            x,
            probs,
            None,
            num_tokens_per_expert.to(torch.int32),
            None,
            None,
        )

    def finish_dispatch(  # type: ignore[override]
        self,
        dispatch_state: tuple[
            Float[torch.Tensor, "num_permuted_tokens d"] | FP8BlockwiseTensor,
            Float[torch.Tensor, " num_permuted_tokens"],
            None,
            Int32[torch.Tensor, " {self.num_local_experts}"],
            int | None,
            Float[torch.Tensor, ""] | None,
        ],
    ) -> tuple[
        tuple[
            Float[torch.Tensor, "num_permuted_tokens d"] | FP8BlockwiseTensor,
            Float[torch.Tensor, " num_permuted_tokens"],
            None,
            Int32[torch.Tensor, " {self.num_local_experts}"],
            int | None,
            Float[torch.Tensor, ""] | None,
        ],
        None,
    ]:
        return dispatch_state, None

    def combine(  # type: ignore[override]
        self,
        output: Float[torch.Tensor, "num_permuted_tokens d"],
        device_mesh: DeviceMesh,
        _context: None,
    ) -> Float[torch.Tensor, "t d"]:
        output = hybrid_ep_combine(
            x=output, handle=self.handle, num_permuted_tokens=output.shape[0]
        )
        return cast("torch.Tensor", output)
