# flake8: noqa: F722
from typing import Any

import torch
from jaxtyping import Float, Int32
from torch.distributed._functional_collectives import (
    all_gather_tensor_autograd,
    reduce_scatter_tensor_autograd,
    wait_tensor,
)
from torch.distributed.device_mesh import DeviceMesh

from ydt_core.experimental.distributed.pipeline_parallel.common import (
    COMBINE_TAG,
    DISPATCH_TAG,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_cpu_object_factory,
    pp_func_factory,
)
from ydt_core.experimental.distributed.pipeline_parallel.resources import (
    NETWORK_RESOURCES,
)
from ydt_core.fp8.tensor import FP8BlockwiseTensor, wait_fp8_tensor
from ydt_core.fp8.tensor import (
    all_gather_tensor_autograd as all_gather_tensor_autograd_fp8,
)
from ydt_core.nn.modules.moe.experts import MoEMLPConfig

from . import EPConfig
from ._base import ExpertTokenDispatcher


@pp_cpu_object_factory(object_tag="all_gather_token_dispatcher")
class AllGatherTokenDispatcher(ExpertTokenDispatcher):
    def __init__(
        self,
        ep_config: EPConfig,
        moe_config: MoEMLPConfig,
        ep_mesh: DeviceMesh,
        async_op: bool,
    ):
        super().__init__()
        self.ep_degree = ep_config.degree
        self.token_drop_capacity_factor = ep_config.token_drop_capacity_factor
        self.num_experts = moe_config.num_experts
        self.top_k = moe_config.top_k
        self.async_op = async_op

        assert self.num_experts % self.ep_degree == 0, (
            "Number of experts must be divisible by EP degree."
        )

        self.num_local_experts = self.num_experts // self.ep_degree
        local_expert_indices_offset = (
            ep_mesh.get_local_rank()
        ) * self.num_local_experts

        self.local_expert_indices = torch.tensor(
            [local_expert_indices_offset + i for i in range(self.num_local_experts)],
            device=torch.cuda.current_device(),
        )

        # dummy last expert that will get all dummy tokens
        self.indices_pad_value = torch.tensor(
            self.num_local_experts, device=torch.cuda.current_device()
        )
        # zero out dummy tokens in unpermute
        self.scores_pad_value = torch.tensor(
            0.0, device=torch.cuda.current_device(), dtype=torch.float32
        )

    def wait_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        if not torch.compiler.is_compiling():
            tensor = (
                wait_fp8_tensor(tensor)
                if isinstance(tensor, FP8BlockwiseTensor)
                else wait_tensor(tensor)  # type: ignore[no-untyped-call]
            )
        return tensor

    @pp_func_factory(physical_resources=NETWORK_RESOURCES, op_name=DISPATCH_TAG)
    def begin_dispatch(
        self,
        x: Float[torch.Tensor, "t d"] | FP8BlockwiseTensor,
        top_k_expert_scores: Float[torch.Tensor, "t {self.top_k}"],
        top_k_expert_indices: Int32[torch.Tensor, "t {self.top_k}"],
        device_mesh: DeviceMesh | None,
    ) -> tuple[
        Float[torch.Tensor, "t*{self.ep_degree} d"] | FP8BlockwiseTensor,
        Float[torch.Tensor, "t*{self.ep_degree} {self.top_k}"],
        Int32[torch.Tensor, "t*{self.ep_degree} {self.top_k}"],
    ]:
        assert device_mesh is not None
        ep_group = device_mesh.get_group()

        top_k_expert_scores = all_gather_tensor_autograd(
            top_k_expert_scores, 0, ep_group
        )
        top_k_expert_indices = all_gather_tensor_autograd(
            top_k_expert_indices, 0, ep_group
        )
        if isinstance(x, FP8BlockwiseTensor):
            x = all_gather_tensor_autograd_fp8(x, 0, ep_group, wait=False)
        else:
            x = all_gather_tensor_autograd(x, 0, ep_group)

        if not self.async_op:
            x = self.wait_tensor(x)
            top_k_expert_scores = self.wait_tensor(top_k_expert_scores)
            top_k_expert_indices = self.wait_tensor(top_k_expert_indices)

        return x, top_k_expert_scores, top_k_expert_indices

    def finish_dispatch(
        self,
        dispatch_state: tuple[
            Float[torch.Tensor, "t*{self.ep_degree} d"] | FP8BlockwiseTensor,
            Float[torch.Tensor, "t*{self.ep_degree} {self.top_k}"],
            Int32[torch.Tensor, "t*{self.ep_degree} {self.top_k}"],
        ],
    ) -> tuple[
        tuple[
            Float[torch.Tensor, "t*{self.ep_degree} d"] | FP8BlockwiseTensor,
            Float[torch.Tensor, "t*{self.ep_degree} {self.top_k}"],
            Int32[torch.Tensor, "t*{self.ep_degree} {self.top_k}"],
            Int32[torch.Tensor, " {self.num_local_experts}"],
            int | None,
            Float[torch.Tensor, ""] | None,
        ],
        Any,
    ]:
        x, top_k_expert_scores, top_k_expert_indices = dispatch_state
        (
            x,
            top_k_expert_scores,
            top_k_expert_indices,
            num_tokens_per_expert,
            token_drop_threshold,
            num_dropped_tokens,
        ) = self._token_dispatch_compute(
            x,
            top_k_expert_scores,
            top_k_expert_indices,
        )

        return (
            (
                x,
                top_k_expert_scores,
                top_k_expert_indices,
                num_tokens_per_expert,
                token_drop_threshold,
                num_dropped_tokens,
            ),
            None,
        )

    @pp_func_factory("GPU", "dispatch_compute")
    def _token_dispatch_compute(
        self,
        x: Float[torch.Tensor, "t*{self.ep_degree} d"] | FP8BlockwiseTensor,
        top_k_expert_scores: Float[torch.Tensor, "t*{self.ep_degree} {self.top_k}"],
        top_k_expert_indices: Int32[torch.Tensor, "t*{self.ep_degree} {self.top_k}"],
    ) -> tuple[
        Float[torch.Tensor, "t*{self.ep_degree} d"] | FP8BlockwiseTensor,
        Float[torch.Tensor, "t*{self.ep_degree} {self.top_k}"],
        Int32[torch.Tensor, "t*{self.ep_degree} {self.top_k}"],
        Int32[torch.Tensor, " {self.num_local_experts}"],
        int | None,
        Float[torch.Tensor, ""] | None,
    ]:
        token_drop_threshold = int(
            x.shape[0]
            * self.top_k
            * (
                self.token_drop_capacity_factor / self.ep_degree
                if self.token_drop_capacity_factor is not None
                else 1
            )
        )

        if self.async_op:
            top_k_expert_indices = self.wait_tensor(top_k_expert_indices)

        # drop non-local tokens
        mask = (top_k_expert_indices >= self.local_expert_indices[0]) & (
            top_k_expert_indices <= self.local_expert_indices[-1]
        )
        top_k_expert_indices = torch.where(
            mask,
            top_k_expert_indices % self.num_local_experts,
            self.indices_pad_value,
        )

        if self.async_op:
            top_k_expert_scores = self.wait_tensor(top_k_expert_scores)

        top_k_expert_scores = torch.where(
            mask,
            top_k_expert_scores,
            self.scores_pad_value,
        )

        num_dropped_tokens = None
        if self.token_drop_capacity_factor is not None:
            num_dropped_tokens = torch.maximum(
                self.scores_pad_value,
                top_k_expert_scores.count_nonzero() - token_drop_threshold,
            ).float()
            # drop disbalance tokens
            flat_sorted = torch.sort(
                top_k_expert_scores.view(-1),
                descending=True,
                stable=True,
            )[0]
            mask = top_k_expert_scores > flat_sorted[token_drop_threshold]
            top_k_expert_indices = torch.where(
                mask, top_k_expert_indices, self.indices_pad_value
            )
            top_k_expert_scores = torch.where(
                mask, top_k_expert_scores, self.scores_pad_value
            )

        num_tokens_per_expert = torch.histc(
            top_k_expert_indices.view(-1),
            bins=self.num_local_experts,
            min=0,
            max=self.num_local_experts - 1,
        )
        if self.async_op:
            x = self.wait_tensor(x)

        return (
            x,
            top_k_expert_scores,
            top_k_expert_indices,
            num_tokens_per_expert,
            token_drop_threshold,
            num_dropped_tokens,
        )

    @pp_func_factory(physical_resources=NETWORK_RESOURCES, op_name=COMBINE_TAG)
    def _token_combine_comm(
        self, output: Float[torch.Tensor, "t_times_ep d"], device_mesh: DeviceMesh
    ) -> Float[torch.Tensor, "t_times_ep//{self.ep_degree} d"]:
        out: torch.Tensor = reduce_scatter_tensor_autograd(
            output, "sum", 0, device_mesh.get_group()
        )
        out = self.wait_tensor(out)
        return out

    def combine(
        self,
        output: Float[torch.Tensor, "t_times_ep d"],
        device_mesh: DeviceMesh | None,
        combine_ctx: Any,
    ) -> Float[torch.Tensor, "t_times_ep//{self.ep_degree} d"]:
        assert device_mesh is not None
        return self._token_combine_comm(output, device_mesh)
