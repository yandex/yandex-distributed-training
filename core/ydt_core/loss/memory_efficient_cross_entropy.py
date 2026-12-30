# flake8: noqa: F722
from typing import ClassVar

import attrs
import torch
from beartype import beartype
from jaxtyping import Float, Int

from ydt_core.data.batch import LMBatchBase
from ydt_core.data.sample import LMSample
from ydt_core.jaxtyping import jaxtyped
from ydt_core.loss._base import LossConfigBase
from ydt_core.loss._cross_entropy_base import CrossEntropyFunctionBase

from .kernels import load_cross_entropy_utils

type Ctx = torch.autograd.function.FunctionCtx


@attrs.define(slots=False)
class MemoryEfficientCrossEntropyLossConfig(
    LossConfigBase[torch.Tensor, LMBatchBase[LMSample]]
):
    type: ClassVar = "MemoryEfficientCrossEntropyLoss"

    def build_module(self) -> "MemoryEfficientCrossEntropyLoss":
        return MemoryEfficientCrossEntropyLoss()


class _MemoryEfficientCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Ctx,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        if logits.dtype not in (torch.bfloat16, torch.half):
            raise TypeError(
                f"MemoryEfficientCrossEntropy requires bf16 or fp16 logits, got {logits.dtype}. "
                "The CUDA kernel only supports reduced floating-point types."
            )

        cross_entropy_utils = load_cross_entropy_utils()
        logits_max = logits.max(dim=-1)[0]
        # sum(exp(logits - max)) via CUDA kernel (float32 accumulation)
        sum_exp = torch.empty(
            logits.shape[0], device=logits.device, dtype=torch.float32
        )
        cross_entropy_utils.sum_exp_minus_max(logits, logits_max, sum_exp, 1.0)
        logsumexp = torch.log(sum_exp, out=sum_exp)

        # loss = logsumexp - (logits[target] - max)  for each token
        target_logits = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        losses = logsumexp - (target_logits.float() - logits_max.float())

        ctx.save_for_backward(logits, logits_max, logsumexp, targets)

        return losses.view(targets.shape)

    @staticmethod
    def backward(
        ctx: Ctx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, None]:
        cross_entropy_utils = load_cross_entropy_utils()

        logits, logits_max, logsumexp, targets_1d = ctx.saved_tensors  # type: ignore[attr-defined]

        # Legacy arg used in dsmt in tensor parallel setup
        is_valid = torch.ones(
            targets_1d.shape[0], device=logits.device, dtype=torch.bool
        )
        grad_output = grad_output.contiguous()

        # In-place CUDA kernel backward: writes gradients directly into logits_2d
        cross_entropy_utils.cross_entropy_backward(
            logits,
            logits_max,
            logsumexp,
            targets_1d,
            is_valid,
            grad_output,
        )

        return logits, None


class MemoryEfficientCrossEntropyLoss(CrossEntropyFunctionBase):
    """Memory-efficient cross-entropy loss."""

    @jaxtyped(typechecker=beartype)
    def _calculate_loss(
        self,
        pred: Float[torch.Tensor, "t v"],
        labels: Int[torch.Tensor, " t"],
    ) -> Float[torch.Tensor, " t"]:
        return _MemoryEfficientCrossEntropy.apply(pred, labels)  # type: ignore[no-any-return, no-untyped-call]
