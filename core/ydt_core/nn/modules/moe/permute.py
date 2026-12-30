# flake8: noqa: F722
import abc
from typing import TYPE_CHECKING, cast

import torch
from jaxtyping import Float, Int32
from transformer_engine.pytorch.permutation import (
    moe_permute,
    moe_permute_with_probs,
    moe_unpermute,
)

from ydt_core.distributed.expert_parallel import EPModule
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_func_factory,
)

if TYPE_CHECKING:
    from ydt_core.nn.modules.moe.experts import MoEMLPConfig

moe_permute = torch.compiler.disable(moe_permute)  # type: ignore[no-untyped-call]
moe_permute_with_probs = torch.compiler.disable(moe_permute_with_probs)  # type: ignore[no-untyped-call]
moe_unpermute = torch.compiler.disable(moe_unpermute)  # type: ignore[no-untyped-call]


class BasePermute(EPModule, abc.ABC):
    def __init__(self, config: "MoEMLPConfig"):
        super().__init__()
        self.config = config

    @abc.abstractmethod
    def permute(
        self,
        x: Float[torch.Tensor, "t {self.config.dim}"],
        top_k_expert_indices: Int32[torch.Tensor, "t {self.config.top_k}"],
        top_k_expert_scores: Float[torch.Tensor, "t {self.config.top_k}"],
        token_drop_threshold: int | None = None,
    ) -> tuple[
        Float[torch.Tensor, "t*{self.config.top_k} {self.config.dim}"],
        Float[torch.Tensor, " t*{self.config.top_k}"] | None,
        Int32[torch.Tensor, "t {self.config.top_k}"] | None,
        Int32[torch.Tensor, "t {self.config.num_experts}//{self.ep_degree}*2+1"] | None,
    ]: ...

    @abc.abstractmethod
    def unpermute(
        self,
        x: Float[torch.Tensor, "t*{self.config.top_k} {self.config.dim}"],
        unpermuted_indices_of_permuted_tokens: Int32[
            torch.Tensor, "t {self.config.top_k}"
        ]
        | None,
        row_map_id: Int32[torch.Tensor, "t {self.config.num_experts}*2+1"] | None,
        top_k_expert_scores: Float[torch.Tensor, "t {self.config.top_k}"],
    ) -> Float[torch.Tensor, "t {self.config.dim}"]: ...


class TorchPermute(BasePermute):
    @pp_func_factory(physical_resource="GPU")
    def permute(
        self,
        x: Float[torch.Tensor, "t {self.config.dim}"],
        top_k_expert_indices: Int32[torch.Tensor, "t {self.config.top_k}"],
        top_k_expert_scores: Float[torch.Tensor, "t {self.config.top_k}"],
        token_drop_threshold: int | None = None,
    ) -> tuple[
        Float[torch.Tensor, "t*{self.config.top_k} {self.config.dim}"],
        Float[torch.Tensor, " t*{self.config.top_k}"],
        Int32[torch.Tensor, "t {self.config.top_k}"] | None,
        Int32[torch.Tensor, "t {self.config.num_experts}//{self.ep_degree}*2+1"] | None,
    ]:
        assert token_drop_threshold is None, (
            "EP with tokendrop only works with transformer-engine permute"
        )
        permuted_indices_of_unpermuted_tokens = torch.argsort(
            top_k_expert_indices.view(-1), stable=True
        )
        x = x[permuted_indices_of_unpermuted_tokens // self.config.top_k]
        top_k_expert_scores = top_k_expert_scores.view(-1)[
            permuted_indices_of_unpermuted_tokens
        ]
        unpermuted_indices_of_permuted_tokens = torch.argsort(
            permuted_indices_of_unpermuted_tokens, stable=True
        ).view(-1, self.config.top_k)
        return (
            x,
            top_k_expert_scores,
            unpermuted_indices_of_permuted_tokens,
            None,
        )

    @pp_func_factory(physical_resource="GPU")
    def unpermute(
        self,
        x: Float[torch.Tensor, "t*{self.config.top_k} {self.config.dim}"],
        unpermuted_indices_of_permuted_tokens: Int32[
            torch.Tensor, "t {self.config.top_k}"
        ]
        | None,
        row_map_id: Int32[torch.Tensor, "t {self.config.num_experts}*2+1"] | None,
        top_k_expert_scores: Float[torch.Tensor, "t {self.config.top_k}"],
    ) -> Float[torch.Tensor, "t {self.config.dim}"]:
        x = x[unpermuted_indices_of_permuted_tokens]
        return x.sum(dim=-2, dtype=torch.float32).type_as(x)


class TransformerEnginePermute(BasePermute):
    @pp_func_factory(physical_resource="GPU")
    def permute(
        self,
        x: Float[torch.Tensor, "t {self.config.dim}"],
        top_k_expert_indices: Int32[torch.Tensor, "t {self.config.top_k}"],
        top_k_expert_scores: Float[torch.Tensor, "t {self.config.top_k}"],
        token_drop_threshold: int | None = None,
    ) -> tuple[
        Float[torch.Tensor, "t*{self.config.top_k} {self.config.dim}"],
        Float[torch.Tensor, " t*{self.config.top_k}"],
        Int32[torch.Tensor, "t {self.config.top_k}"] | None,
        Int32[torch.Tensor, "t {self.config.num_experts}//{self.ep_degree}*2+1"] | None,
    ]:
        self.shape_before_permute = x.shape
        num_local_experts = self.config.num_experts // self.ep_degree
        num_tokens = top_k_expert_scores.size(0)

        top_k_expert_scores = top_k_expert_scores.new_zeros(
            num_tokens,
            self.config.num_experts + 1,  # +1 because of dummy expert in EP
        ).scatter(1, top_k_expert_indices, top_k_expert_scores)[:, :num_local_experts]
        top_k_expert_indices = top_k_expert_indices.new_zeros(
            num_tokens,
            self.config.num_experts + 1,
            dtype=torch.int32,  # +1 because of dummy expert in EP
        ).scatter(1, top_k_expert_indices, 1)[:, :num_local_experts]

        x, top_k_expert_scores, row_map_id = moe_permute_with_probs(
            x,
            probs=top_k_expert_scores,
            routing_map=top_k_expert_indices,
            num_out_tokens=token_drop_threshold
            if token_drop_threshold is not None
            else num_tokens * self.config.top_k,
        )

        return (
            x,
            top_k_expert_scores,
            None,
            row_map_id,
        )

    @pp_func_factory(physical_resource="GPU")
    def unpermute(
        self,
        x: Float[torch.Tensor, "t*{self.config.top_k} {self.config.dim}"],
        unpermuted_indices_of_permuted_tokens: Int32[
            torch.Tensor, "t {self.config.top_k}"
        ]
        | None,
        row_map_id: Int32[torch.Tensor, "t {self.config.num_experts}*2+1"] | None,
        top_k_expert_scores: Float[torch.Tensor, "t {self.config.top_k}"],
    ) -> Float[torch.Tensor, "t {self.config.dim}"]:
        return cast(
            "torch.Tensor",
            moe_unpermute(
                x,
                row_id_map=row_map_id,
                restore_shape=self.shape_before_permute,
            ),
        )


class TransformerEngineIndexPermute(BasePermute):
    """Permutes by top-k indices instead of a dense ``[t, num_experts]`` mask.

    The mask map costs more than linearly in ``num_experts``; this one scales
    with ``top_k``. It cannot express "local experts only", so no AllGather EP.
    Scores are merged at unpermute — transformer-engine has no permute-time
    probs for this map type.
    """

    @pp_func_factory(physical_resource="GPU")
    def permute(
        self,
        x: Float[torch.Tensor, "t {self.config.dim}"],
        top_k_expert_indices: Int32[torch.Tensor, "t {self.config.top_k}"],
        top_k_expert_scores: Float[torch.Tensor, "t {self.config.top_k}"],
        token_drop_threshold: int | None = None,
    ) -> tuple[
        Float[torch.Tensor, "t*{self.config.top_k} {self.config.dim}"],
        None,
        None,
        Int32[torch.Tensor, "t {self.config.num_experts}//{self.ep_degree}*2+1"] | None,
    ]:
        assert self.ep_degree == 1, (
            "Index permute cannot restrict the routing map to local experts;"
            " use transformer-engine permute with EP"
        )
        num_out_tokens = (
            token_drop_threshold
            if token_drop_threshold is not None
            else top_k_expert_indices.size(0) * self.config.top_k
        )
        x, row_map_id = moe_permute(
            x,
            routing_map=top_k_expert_indices,
            num_out_tokens=num_out_tokens,
            map_type="index",
        )
        return x, None, None, row_map_id

    @pp_func_factory(physical_resource="GPU")
    def unpermute(
        self,
        x: Float[torch.Tensor, "t*{self.config.top_k} {self.config.dim}"],
        unpermuted_indices_of_permuted_tokens: Int32[
            torch.Tensor, "t {self.config.top_k}"
        ]
        | None,
        row_map_id: Int32[torch.Tensor, "t {self.config.num_experts}*2+1"] | None,
        top_k_expert_scores: Float[torch.Tensor, "t {self.config.top_k}"],
    ) -> Float[torch.Tensor, "t {self.config.dim}"]:
        return cast(
            "torch.Tensor",
            moe_unpermute(
                x,
                row_id_map=row_map_id,
                merging_probs=top_k_expert_scores,
                map_type="index",
            ),
        )
