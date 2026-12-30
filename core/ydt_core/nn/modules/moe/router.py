# flake8: noqa: F722
import abc
import functools
from collections.abc import Iterable, Sequence
from typing import Any, ClassVar, Literal

import attrs
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
import tyro
from beartype import beartype
from jaxtyping import Bool, Float, Float32, Int32, Integer
from torch.distributed._functional_collectives import all_reduce, wait_tensor

from ydt_core.adapters import ModuleWithHFStateDictAdapter, get_named_parameters
from ydt_core.compile import CompileConfig, CompiledModuleBase
from ydt_core.distributed.context_parallel import CPModule
from ydt_core.distributed.fsdp import DPCPModule
from ydt_core.dtype import TORCH_DTYPE_MAP
from ydt_core.experimental.distributed.pipeline_parallel.common import (
    LBL_TAG,
    ROUTER_TAG,
    ZLOSS_TAG,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_module_factory,
)
from ydt_core.experimental.optim.optimizers2d.param import Optimizer2DParam
from ydt_core.hf_format import HFFormat
from ydt_core.jaxtyping import jaxtyped
from ydt_core.logging.metrics.activations import ActivationStatsMixin
from ydt_core.logging.metrics.metric import ReduceOp
from ydt_core.nn import flops
from ydt_core.nn.initialization import WeightInitConfig, initialize_linear_normal
from ydt_core.nn.modules import (
    ModuleBase,
    ModuleConfigBase,
    ModuleWithOptimizerHook,
)
from ydt_core.nn.modules.linear import LinearWithResetParameters


def sum_router_scores(
    scores: torch.Tensor, padding_mask: torch.Tensor | None
) -> torch.Tensor:
    if padding_mask is not None:
        scores = scores.masked_fill(padding_mask.unsqueeze(-1), 0)
    return scores.sum(dim=0)


@attrs.define(slots=False)
class LoadBalancingLossConfig:
    coef: float = attrs.field(kw_only=True, validator=attrs.validators.ge(0))
    macro: bool = True

    def build_module(self) -> "LoadBalancingLoss":
        return LoadBalancingLoss(self)


@pp_module_factory(physical_resource="GPU", op_name=LBL_TAG)
class LoadBalancingLoss(DPCPModule, CPModule, ActivationStatsMixin, nn.Module):
    def __init__(self, config: LoadBalancingLossConfig):
        super().__init__()
        self.config = config

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        x: torch.Tensor,
        expert_score_sums_list: list[Float32[torch.Tensor, " num_experts"]],
        num_tokens_per_expert_list: list[Int32[torch.Tensor, " num_experts"]],
        scale_factor: float | Float[torch.Tensor, ""] | None = None,
    ) -> torch.Tensor:
        expert_score_sums = torch.stack(expert_score_sums_list)
        num_tokens_per_expert = torch.stack(num_tokens_per_expert_list)
        if self.config.macro and self.dp_cp_mesh is not None:
            num_tokens_per_expert = all_reduce(
                num_tokens_per_expert, reduceOp="sum", group=self.dp_cp_mesh.get_group()
            )
            if not torch.compiler.is_compiling():
                num_tokens_per_expert = wait_tensor(num_tokens_per_expert)  # type: ignore[no-untyped-call]
        elif self.cp_mesh is not None:
            num_tokens_per_expert = all_reduce(
                num_tokens_per_expert, reduceOp="sum", group=self.cp_mesh.get_group()
            )
            if not torch.compiler.is_compiling():
                num_tokens_per_expert = wait_tensor(num_tokens_per_expert)  # type: ignore[no-untyped-call]
        loss = expert_score_sums.mul(
            num_tokens_per_expert.div(num_tokens_per_expert.sum(dim=1, keepdim=True)),
        ).sum(dim=1).mean() * expert_score_sums.size(-1)
        if scale_factor is not None:
            loss = loss * scale_factor
        self.save_activation_stat("loss", loss, ReduceOp.AVG)
        return attach_auxiliary_loss(x, loss * self.config.coef)


@attrs.define(slots=False)
class ZLossConfig:
    coef: float = attrs.field(kw_only=True, validator=attrs.validators.gt(0))

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        """FP32 logsumexp and pointwise reductions contain no counted contractions."""
        return flops.FlopCount()

    def build_module(self) -> "ZLoss":
        return ZLoss(self)


@pp_module_factory(physical_resource="GPU", op_name=ZLOSS_TAG)
class ZLoss(ActivationStatsMixin, nn.Module):
    def __init__(self, config: ZLossConfig):
        super().__init__()
        self.config = config

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        x: Float[torch.Tensor, "t d"],
        padding_mask: Bool[torch.Tensor, " t"] | None = None,
        scale_factor: float | Float[torch.Tensor, ""] | None = None,
    ) -> Float[torch.Tensor, ""]:
        # logsumexp over hidden dim (computed in float32 for numerical stability) -> shape (t,)
        loss = torch.logsumexp(x.float(), dim=-1).square()
        if padding_mask is not None:
            loss = loss.masked_fill(padding_mask, 0.0)
        loss = loss.sum()
        if scale_factor is not None:
            loss = loss * scale_factor
        self.save_activation_stat("loss", loss, ReduceOp.AVG)
        return loss * self.config.coef


@attrs.define(slots=False)
class TopKRouterConfig(ModuleConfigBase["TopKRouter"]):
    initialization: WeightInitConfig = attrs.field(
        factory=WeightInitConfig, kw_only=True
    )
    type: ClassVar = "TopKRouter"
    dim: int = tyro.MISSING
    bias: bool = tyro.MISSING
    num_experts: int = tyro.MISSING
    top_k: int = tyro.MISSING
    gating: Literal["softmax", "sigmoid"] = "softmax"
    router_dtype: Literal["float32"] | None = None
    bias_correction: bool = False
    """DeepSeek-style auxiliary-loss-free load balancing via a per-expert
    selection bias, updated once per optimizer step (see ``TopKRouter``)."""
    bias_update_factor: float = 0.0
    """Only used when ``bias_correction`` is set."""

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        """One dim->num_experts linear costs 6N*dim*num_experts forward+backward.

        N=tokens; top_k does not reduce projection work. Dtype policy sets buckets.
        """
        if self.top_k > self.num_experts:
            raise ValueError("Cannot select more experts than exist")
        return flops.linear(
            sum(sequence_lengths),
            self.dim,
            self.num_experts,
            precision=precision.for_router(self.router_dtype),
        )

    def build_module(self) -> "TopKRouter":
        return TopKRouter(self)


@pp_module_factory(physical_resource="GPU", op_name=ROUTER_TAG)
class TopKRouter(
    DPCPModule,
    CPModule,
    CompiledModuleBase[CompileConfig],
    ModuleBase,
    ModuleWithHFStateDictAdapter,
    ModuleWithOptimizerHook,
):
    """TopK MoE router.

    ``config.gating`` selects the gating function (softmax or DeepSeek-style
    sigmoid). When ``config.bias_correction`` is set, the router additionally
    performs DeepSeek-style auxiliary-loss-free load balancing via two extra
    buffers:

    - ``e_score_correction_bias``: per-expert bias added to scores ONLY during
      top-k selection. ``requires_grad=False``; updated outside the model by
      the trainer once per real optimizer step via :meth:`on_optimizer_post_step`.
    - ``tokens_per_expert``: per-expert token counts accumulated during the
      forward pass; batched-all-reduced across DP+CP in
      :meth:`optimizer_hook_all_reduce_buffer` and then consumed (and zeroed)
      in :meth:`on_optimizer_post_step`.

    Both are ``None`` and the hooks are no-ops when ``bias_correction`` is unset.
    """

    config: TopKRouterConfig
    e_score_correction_bias: torch.Tensor | None
    tokens_per_expert: torch.Tensor | None

    def __init__(self, config: TopKRouterConfig):
        super().__init__()
        self.config = config
        self.gate = LinearWithResetParameters(
            config.dim,
            config.num_experts,
            bias=config.bias,
            reset_parameters_fn=functools.partial(
                initialize_linear_normal,
                std=config.initialization.input_std,
            ),
        )
        self.token_choice_impl: TokenChoiceImplBase = TopKChoiceImpl(config)
        if config.bias_correction:
            self.register_buffer(
                "e_score_correction_bias",
                torch.zeros(config.num_experts, dtype=torch.float32),
                persistent=True,
            )
            self.register_buffer(
                "tokens_per_expert",
                torch.zeros(config.num_experts, dtype=torch.float32),
                persistent=False,
            )
            self.register_load_state_dict_post_hook(  # type: ignore[no-untyped-call]
                self._reset_token_counts_after_load
            )
        else:
            self.e_score_correction_bias = None
            self.tokens_per_expert = None

    def _reset_token_counts_after_load(
        self, _module: nn.Module, _incompatible_keys: object
    ) -> None:
        # The checkpoint restores the selection bias; to_empty leaves the step counter uninitialized.
        assert self.tokens_per_expert is not None
        self.tokens_per_expert.zero_()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.config.bias_correction:
            assert self.e_score_correction_bias is not None
            assert self.tokens_per_expert is not None
            torch.nn.init.zeros_(self.e_score_correction_bias)
            torch.nn.init.zeros_(self.tokens_per_expert)

    def compute_router_logits(self, x: torch.Tensor) -> torch.Tensor:
        if self.config.router_dtype is not None:
            dtype = TORCH_DTYPE_MAP[self.config.router_dtype]
            return F.linear(
                x.to(dtype),
                self.gate.weight.to(dtype),
                self.gate.bias.to(dtype) if self.gate.bias is not None else None,
            )
        return self.gate(x)

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        x: Float[torch.Tensor, "t {self.config.dim}"],
        padding_mask: Bool[torch.Tensor, " t"] | None = None,
        *,
        routed_expert_ids: Integer[torch.Tensor, "t {self.config.top_k}"] | None = None,
        replay_token_mask: Bool[torch.Tensor, " t"] | None = None,
    ) -> tuple[
        Float32[torch.Tensor, " {self.config.num_experts}"],
        Float[torch.Tensor, "t {self.config.top_k}"],
        Int32[torch.Tensor, "t {self.config.top_k}"],
        Int32[torch.Tensor, " {self.config.num_experts}"],
    ]:
        """Return per-expert score sums, per-token top-k weights and indices, and counts.

        Padding is excluded from the sums and counts only.
        """
        self.save_activation_stat("input", x, ReduceOp.ABSMAX)

        # scores shape (num_tokens, num_experts)
        expert_scores = self.compute_router_logits(x)
        self.save_activation_stat("scores", expert_scores, ReduceOp.ABSMAX)

        # gating is performed in float32 to avoid loss explosion
        if self.config.gating == "sigmoid":
            expert_scores = expert_scores.to(torch.float32).sigmoid()
        else:
            expert_scores = F.softmax(expert_scores, dim=-1, dtype=torch.float32)

        # top scores shape (num_tokens, top_k)
        token_choice_impl = self.token_choice_impl
        if routed_expert_ids is None:
            top_k_expert_scores, top_k_expert_indices = token_choice_impl(
                expert_scores, self.e_score_correction_bias
            )
        else:
            if not isinstance(token_choice_impl, TokenChoiceImplWithReplayBase):
                raise ValueError(
                    f"{type(token_choice_impl).__name__} does not support overriding expert choices; "
                    "use an implementation derived from TokenChoiceImplWithReplayBase."
                )
            top_k_expert_scores, top_k_expert_indices = token_choice_impl(
                expert_scores,
                self.e_score_correction_bias,
                routed_expert_ids=routed_expert_ids,
                replay_token_mask=replay_token_mask,
            )

        # group tokens together by expert indices from 0 to num_experts - 1 and pass that to experts forward
        num_tokens_per_expert = torch.histc(
            top_k_expert_indices.view(-1),
            bins=self.config.num_experts,
            min=0,
            max=self.config.num_experts - 1,
        )
        if padding_mask is not None:
            num_tokens_per_expert_masked = torch.histc(
                top_k_expert_indices.masked_fill(
                    padding_mask.unsqueeze(1), self.config.num_experts
                ).view(-1),
                bins=self.config.num_experts,
                min=0,
                max=self.config.num_experts - 1,
            )
        else:
            num_tokens_per_expert_masked = num_tokens_per_expert

        # This mirrors torchtitan's MoE.forward
        # NOTE: with full activation checkpointing this counter is double-
        # counted, but torch.sign() in the update step makes that harmless.
        if self.config.bias_correction and self.training:
            assert self.tokens_per_expert is not None
            with torch.no_grad():
                self.tokens_per_expert.add_(num_tokens_per_expert_masked.float())

        return (
            sum_router_scores(expert_scores, padding_mask),
            top_k_expert_scores,
            top_k_expert_indices,
            num_tokens_per_expert_masked,
        )

    def optimizer_hook_all_reduce_buffer(self) -> list[torch.Tensor]:
        if not self.config.bias_correction:
            return []
        assert self.tokens_per_expert is not None
        return [self.tokens_per_expert]

    def on_optimizer_post_step(self) -> None:
        if not self.config.bias_correction:
            return
        assert self.tokens_per_expert is not None
        assert self.e_score_correction_bias is not None
        with torch.no_grad():
            tokens_per_expert = self.tokens_per_expert.float()
            # If no tokens were observed (e.g. eval-only step), skip.
            if tokens_per_expert.sum() == 0:
                return
            expert_bias_delta = self.config.bias_update_factor * torch.sign(
                tokens_per_expert.mean() - tokens_per_expert
            )
            # subtract mean to keep biases zero-centred
            expert_bias_delta = expert_bias_delta - expert_bias_delta.mean()
            self.e_score_correction_bias.add_(expert_bias_delta)
            self.tokens_per_expert.zero_()

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {
            f"gate.{key}": value
            for key, value in state_dict.items()
            if key != "e_score_correction_bias"
        }
        if "e_score_correction_bias" in state_dict:
            out["e_score_correction_bias"] = state_dict["e_score_correction_bias"]
        return out

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {
            key.removeprefix("gate."): value
            for key, value in state_dict.items()
            if key.startswith("gate.")
        }
        if "e_score_correction_bias" in state_dict:
            out["e_score_correction_bias"] = state_dict["e_score_correction_bias"]
        return out

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> Iterable[str]:
        return (
            *(fqn for fqn, _ in get_named_parameters(self.gate)),
            *(("e_score_correction_bias",) if self.config.bias_correction else ()),
        )

    def transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, Optimizer2DParam]:
        return {key: Optimizer2DParam(value) for key, value in state_dict.items()}

    def reverse_transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        return state_dict


class AutoAuxiliaryLoss(torch.autograd.Function):
    """An autograd function that triggers the backward pass for an auxiliary loss."""

    @staticmethod
    def forward(
        ctx: Any, activation: torch.Tensor, aux_loss: torch.Tensor
    ) -> torch.Tensor:
        ctx.save_for_backward(aux_loss)
        return activation

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        (aux_loss,) = ctx.saved_tensors
        aux_loss_grad = torch.ones_like(aux_loss)
        return grad_output, aux_loss_grad


def attach_auxiliary_loss(
    activation: torch.Tensor, aux_loss: torch.Tensor
) -> torch.Tensor:
    """Attach an auxiliary loss to an activation.

    Attach an auxiliary loss to an activation. with an autograd function in order to trigger gradients for the aux loss in the backwards pass.
    """
    return AutoAuxiliaryLoss.apply(activation, aux_loss)  # type: ignore[no-untyped-call,no-any-return]


class TokenChoiceImplBase(abc.ABC):
    def __init__(self, config: TopKRouterConfig):
        self.config = config

    @abc.abstractmethod
    def __call__(
        self,
        expert_scores: Float32[torch.Tensor, "t {self.config.num_experts}"],
        expert_bias: Float32[torch.Tensor, " {self.config.num_experts}"] | None = None,
    ) -> tuple[
        Float32[torch.Tensor, "t {self.config.top_k}"],
        Int32[torch.Tensor, "t {self.config.top_k}"],
    ]: ...


class TokenChoiceImplWithReplayBase(TokenChoiceImplBase):
    @abc.abstractmethod
    def __call__(
        self,
        expert_scores: Float32[torch.Tensor, "t {self.config.num_experts}"],
        expert_bias: Float32[torch.Tensor, " {self.config.num_experts}"] | None = None,
        *,
        routed_expert_ids: Integer[torch.Tensor, "t {self.config.top_k}"] | None = None,
        replay_token_mask: Bool[torch.Tensor, " t"] | None = None,
    ) -> tuple[
        Float32[torch.Tensor, "t {self.config.top_k}"],
        Int32[torch.Tensor, "t {self.config.top_k}"],
    ]: ...


class TopKChoiceImpl(TokenChoiceImplWithReplayBase):
    @jaxtyped(typechecker=beartype)
    def __call__(
        self,
        expert_scores: Float32[torch.Tensor, "t {self.config.num_experts}"],
        expert_bias: Float32[torch.Tensor, " {self.config.num_experts}"] | None = None,
        *,
        routed_expert_ids: Integer[torch.Tensor, "t {self.config.top_k}"] | None = None,
        replay_token_mask: Bool[torch.Tensor, " t"] | None = None,
    ) -> tuple[
        Float32[torch.Tensor, "t {self.config.top_k}"],
        Int32[torch.Tensor, "t {self.config.top_k}"],
    ]:
        selection_scores = (
            expert_scores if expert_bias is None else expert_scores + expert_bias
        )
        selected_scores, selected_expert_ids = torch.topk(
            selection_scores, k=self.config.top_k, dim=-1
        )
        if routed_expert_ids is not None:
            assert replay_token_mask is not None
            selected_expert_ids = torch.where(
                replay_token_mask[:, None],
                routed_expert_ids,
                selected_expert_ids,
            )
        # Bias affects selection only; replay also uses the current unbiased scores.
        if expert_bias is not None or routed_expert_ids is not None:
            selected_scores = expert_scores.gather(-1, selected_expert_ids)
        weights = selected_scores / selected_scores.sum(dim=-1, keepdim=True)
        return weights, selected_expert_ids.to(torch.int32)


class DebugTokenChoiceImpl(TokenChoiceImplBase):
    @jaxtyped(typechecker=beartype)
    def __call__(
        self,
        expert_scores: Float32[torch.Tensor, "t {self.config.num_experts}"],
        expert_bias: Float32[torch.Tensor, " {self.config.num_experts}"] | None = None,
    ) -> tuple[
        Float32[torch.Tensor, "t {self.config.top_k}"],
        Int32[torch.Tensor, "t {self.config.top_k}"],
    ]:
        top_k_expert_indices = (
            torch.arange(
                expert_scores.size(0) * self.config.top_k,
                device=expert_scores.device,
                dtype=torch.int32,
            ).view(expert_scores.size(0), self.config.top_k)
            % self.config.num_experts
        )
        top_k_expert_scores = expert_scores.gather(dim=1, index=top_k_expert_indices)
        return top_k_expert_scores, top_k_expert_indices
