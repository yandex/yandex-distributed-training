# flake8: noqa: F722
from typing import Any, ClassVar, Self

import attrs
import torch
from beartype import beartype
from jaxtyping import Bool, Float, Int

from ydt_core.compile import CompileConfig
from ydt_core.data.batch import LMBatchBase
from ydt_core.data.sample import LMSample
from ydt_core.experimental.distributed.pipeline_parallel.common import CROSS_ENTROPY_TAG
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_module_factory,
)
from ydt_core.jaxtyping import jaxtyped
from ydt_core.loss._base import FusedLossModuleBase, LossConfigBase
from ydt_core.loss._cross_entropy_base import (
    save_source_losses,
    source_data_for_metrics,
)
from ydt_core.nn.modules.output import softcap_logits

type Ctx = Any

IGNORE_INDEX = -100


@attrs.define(slots=False)
class ChunkedFlashCrossEntropyLossConfig(
    LossConfigBase[torch.Tensor, LMBatchBase[LMSample]]
):
    """Output projection and FlashAttention CE fused over token chunks.

    Gradients are computed during forward, so the full logits matrix never exists.
    """

    type: ClassVar[str] = "ChunkedFlashCrossEntropyLoss"

    chunk_size: int = attrs.field(default=4096, validator=attrs.validators.gt(0))
    # Total probability of the non-target classes, as in YASEQ.
    smoothing: float = attrs.field(
        default=0.0,
        validator=attrs.validators.and_(attrs.validators.ge(0), attrs.validators.le(1)),
    )
    z_loss: float = attrs.field(default=0.0, validator=attrs.validators.ge(0))

    def build_module(self) -> "ChunkedFlashCrossEntropyLoss":
        return ChunkedFlashCrossEntropyLoss(self)


class _ChunkedLinearFlashCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        labels: torch.Tensor,
        token_weights: torch.Tensor,
        config: ChunkedFlashCrossEntropyLossConfig,
        logit_softcap: float | None,
        grad_enabled: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from flash_attn.ops.triton.cross_entropy import (  # type: ignore[import-untyped]  # noqa: PLC0415
            cross_entropy_loss,
        )

        hidden_grad, weight_grad, bias_grad = (
            grad_enabled and needed for needed in ctx.needs_input_grad[:3]
        )
        num_tokens = hidden.shape[0]
        smoothing = config.smoothing
        if smoothing:
            vocab_size = weight.shape[0]
            if vocab_size <= 1:
                raise ValueError("Label smoothing requires at least two classes")
            # The kernel spreads smoothing over all classes; YASEQ excludes the target.
            smoothing *= vocab_size / (vocab_size - 1)

        # FP16 hidden gradients can overflow before the upstream loss scale is applied.
        grad_hidden = (
            torch.empty_like(
                hidden,
                dtype=torch.float32 if hidden.dtype == torch.float16 else hidden.dtype,
            )
            if hidden_grad
            else None
        )
        # Round once after all chunks and the upstream loss scale have been applied.
        grad_weight = (
            torch.zeros_like(
                weight, dtype=torch.promote_types(weight.dtype, torch.float32)
            )
            if weight_grad
            else None
        )
        grad_bias = (
            torch.zeros_like(bias, dtype=torch.promote_types(bias.dtype, torch.float32))
            if bias is not None and bias_grad
            else None
        )
        token_losses = torch.empty(
            num_tokens, dtype=torch.float32, device=hidden.device
        )
        needs_grad = hidden_grad or weight_grad or bias_grad

        for start in range(0, num_tokens, config.chunk_size):
            end = min(start + config.chunk_size, num_tokens)
            hidden_chunk = hidden[start:end]
            with torch.set_grad_enabled(needs_grad):
                raw_logits = torch.nn.functional.linear(
                    hidden_chunk.detach(),
                    weight.detach(),
                    None if bias is None else bias.detach(),
                ).requires_grad_(needs_grad)
                logits = softcap_logits(raw_logits, logit_softcap)
                losses, _ = cross_entropy_loss(
                    logits,
                    labels[start:end].contiguous(),
                    label_smoothing=smoothing,
                    lse_square_scale=config.z_loss,
                    inplace_backward=True,
                )
                if needs_grad:
                    (grad_logits,) = torch.autograd.grad(
                        losses, raw_logits, grad_outputs=token_weights[start:end]
                    )
            token_losses[start:end] = losses.detach()
            del raw_logits, logits, losses
            if not needs_grad:
                continue
            if grad_hidden is not None:
                grad_hidden[start:end] = (
                    torch.mm(
                        grad_logits,
                        weight.to(grad_logits.dtype),
                        out_dtype=torch.float32,
                    )
                    if grad_logits.dtype == torch.float16
                    else grad_logits @ weight
                )
            if grad_weight is not None:
                torch.addmm(
                    grad_weight,
                    grad_logits.T,
                    hidden_chunk.to(grad_logits.dtype),
                    out_dtype=grad_weight.dtype,
                    out=grad_weight,
                )
            if grad_bias is not None:
                grad_bias.add_(grad_logits.sum(dim=0, dtype=grad_bias.dtype))
            del grad_logits

        ctx.save_for_backward(grad_hidden, grad_weight, grad_bias)
        ctx.backward_done = False
        weighted_losses = token_losses.mul(token_weights)
        ctx.mark_non_differentiable(weighted_losses)
        return weighted_losses.sum(), weighted_losses

    @staticmethod
    def backward(
        ctx: Ctx, grad_loss: torch.Tensor, _grad_token_losses: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, ...]:
        if ctx.backward_done:
            raise RuntimeError(
                "ChunkedFlashCrossEntropyLoss scales precomputed gradients in place "
                "and supports a single backward pass"
            )
        ctx.backward_done = True
        grads = tuple(
            None if grad is None else grad.mul_(grad_loss.to(grad.dtype))
            for grad in ctx.saved_tensors
        )
        return (*grads, None, None, None, None, None)


@pp_module_factory("GPU", op_name=CROSS_ENTROPY_TAG)
class ChunkedFlashCrossEntropyLoss(FusedLossModuleBase[LMBatchBase[LMSample]]):
    """Liger-like memory with FlashAttention CE speed.

    Each chunk materialises its logits, the FlashAttention Triton kernel writes the
    logits gradient in place, and the chunk's contribution to the input, weight and
    bias gradients is accumulated immediately. Backward only scales these gradients,
    so the projection runs three GEMMs in total and is never replayed. Masks and
    per-token weights are folded in during forward. The loss supports one backward
    pass and must not be placed inside activation checkpointing, which would repeat
    the whole forward.
    """

    def __init__(self, config: ChunkedFlashCrossEntropyLossConfig) -> None:
        super().__init__()
        self.config = config

    def apply_compile(self, config: CompileConfig) -> Self:
        # The chunk loop runs autograd inside forward and must stay eager.
        return self

    @torch.compiler.disable()  # type: ignore[no-untyped-call, misc]
    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        hidden: Float[torch.Tensor, "t h"],
        /,
        *,
        weight: Float[torch.Tensor, "v h"],
        bias: Float[torch.Tensor, " v"] | None,
        logit_softcap: float | None = None,
        batch: LMBatchBase[LMSample] | None = None,
        labels: Int[torch.Tensor, " t"] | None = None,
        loss_mask: Bool[torch.Tensor, " t"] | None = None,
        per_token_loss_weights: Float[torch.Tensor, " t"] | None = None,
    ) -> Float[torch.Tensor, ""]:
        if batch is not None:
            labels = batch.labels
            loss_mask = batch.loss_mask
            per_token_loss_weights = batch.per_token_loss_weights
        if labels is None:
            raise ValueError("Fused cross entropy requires labels")
        if loss_mask is not None:
            labels = labels.masked_fill(~loss_mask, IGNORE_INDEX)
        # FlashAttention silently returns an inconsistent gradient for invalid targets.
        vocab_size = weight.shape[0]
        torch._assert_async(
            ((labels == IGNORE_INDEX) | ((labels >= 0) & (labels < vocab_size))).all(),
            "Flash cross entropy target outside vocabulary",
        )
        token_weights = torch.ones(
            labels.shape, dtype=torch.float32, device=labels.device
        )
        if per_token_loss_weights is not None:
            token_weights = token_weights.mul(per_token_loss_weights)
        if loss_mask is not None:
            token_weights = token_weights.masked_fill(loss_mask.logical_not(), 0)
        loss, token_losses = _ChunkedLinearFlashCrossEntropy.apply(  # type: ignore[no-untyped-call]
            hidden,
            weight,
            bias,
            labels,
            token_weights,
            self.config,
            logit_softcap,
            torch.is_grad_enabled(),
        )
        source_data = source_data_for_metrics(batch, self)
        if source_data is not None:
            save_source_losses(token_losses, loss_mask, source_data, self)
        return loss  # type: ignore[no-any-return]
