from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from torch import nn
from ydt_core.loss.mtp import prepare_mtp_targets
from ydt_core.nn.modules.output import project_logits

from ydt_rl.contracts import EntropyMode

from . import entropy_from_logits, logprobs_from_logits

if TYPE_CHECKING:
    from ydt_core.data.batch import LMBatchBase
    from ydt_core.data.sample import LMSample


@torch.compiler.disable  # type: ignore[misc]
def _liger_logprobs(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    calculate_entropy: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    from liger_kernel.ops.fused_linear_scaled_cross_entropy import (  # type: ignore[import-untyped]  # noqa: PLC0415
        LigerFusedLinearScaledCrossEntropyFunction,
    )

    result = LigerFusedLinearScaledCrossEntropyFunction.apply(
        hidden, weight, labels, temperature, -100, 1, calculate_entropy
    )
    if calculate_entropy:
        nll, entropy = result
        return -nll, entropy
    return -result, None


@torch.compiler.disable  # type: ignore[misc]
def _fused_entropy_logprobs(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    entropy: EntropyMode,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    from .fused_entropy import head  # noqa: PLC0415

    return head(hidden, weight, labels, temperature=temperature, mode=entropy.value)


def _torch_logprobs(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    logit_softcap: float | None,
    labels: torch.Tensor,
    temperature: float,
    calculate_entropy: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        logits = (
            project_logits(
                hidden.float(), weight.float(), bias.float() if bias is not None else None, logit_softcap
            )
            / temperature
        )
        log_probs = logprobs_from_logits(logits, labels)
        entropy = entropy_from_logits(logits) if calculate_entropy else None
    return log_probs, entropy


class LogProbs(nn.Module):
    def __init__(
        self,
        *,
        impl: str = "fused_entropy",
        temperature: float = 1.0,
        entropy: EntropyMode = EntropyMode.NONE,
    ) -> None:
        super().__init__()
        if impl not in ("liger", "fused_entropy", "torch"):
            raise ValueError(f"Unknown fused_lm_head_impl: {impl!r}")
        self.impl = impl
        self.configure(temperature=temperature, entropy=entropy)

    def configure(self, *, temperature: float, entropy: EntropyMode) -> None:
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"temperature must be a positive finite float, got {temperature}")
        self.temperature = temperature
        self.entropy = entropy

    def forward(
        self,
        hidden: torch.Tensor,
        /,
        *,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        logit_softcap: float | None,
        batch: LMBatchBase[LMSample],
    ) -> torch.Tensor:
        assert batch.labels is not None
        if self.impl != "torch" and (bias is not None or logit_softcap is not None):
            raise ValueError(
                f"{self.impl} does not support output bias or logit softcap. Select torch explicitly."
            )
        temperature, entropy_mode = self.temperature, self.entropy
        log_probs: torch.Tensor
        entropy: torch.Tensor | None
        if self.impl == "fused_entropy":
            log_probs, entropy = _fused_entropy_logprobs(
                hidden, weight, batch.labels, temperature, entropy_mode
            )
        elif self.impl == "torch":
            log_probs, entropy = _torch_logprobs(
                hidden,
                weight,
                bias,
                logit_softcap,
                batch.labels.long(),
                temperature,
                entropy_mode != EntropyMode.NONE,
            )
        elif self.impl == "liger":
            log_probs, entropy = _liger_logprobs(
                hidden, weight, batch.labels, temperature, entropy_mode != EntropyMode.NONE
            )
        else:
            raise ValueError(f"Unknown fused_lm_head_impl: {self.impl!r}")
        if entropy_mode == EntropyMode.NONE:
            return log_probs.unsqueeze(0)
        if entropy is None:
            raise RuntimeError(f"The fused LM head did not return entropy for mode {entropy_mode.value!r}")
        if entropy_mode == EntropyMode.METRIC:
            # Liger skips entropy backward for None, but stack materializes a zero gradient.
            entropy = entropy.detach()
        return torch.stack((log_probs, entropy))


class MTPLogProbs(nn.Module):
    def __init__(self, logprobs: LogProbs, group: torch.distributed.ProcessGroup | None) -> None:
        super().__init__()
        self.logprobs = logprobs
        self.group = group

    def forward(
        self,
        hidden: torch.Tensor,
        /,
        *,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        logit_softcap: float | None,
        batch: LMBatchBase[LMSample],
    ) -> torch.Tensor:
        # RL has no next token for the final position of each packed sequence.
        future = prepare_mtp_targets(batch, self.group, ignore_last_label=True)
        assert future.labels is not None and future.loss_mask is not None
        invalid = ~future.loss_mask
        values = self.logprobs(
            hidden,
            weight=weight,
            bias=bias,
            logit_softcap=logit_softcap,
            batch=replace(future, labels=future.labels.masked_fill(invalid, 0)),
        )
        return values[0].masked_fill(invalid, 0)
