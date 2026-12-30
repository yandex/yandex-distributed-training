from __future__ import annotations

import math

import torch
from flash_attn.ops.triton.cross_entropy import cross_entropy_loss  # type: ignore[import-untyped]


def logprobs_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    if logits.dim() != 2:
        raise ValueError(f"logits must be 2D, got {logits.shape}")
    if labels.shape != logits.shape[:1]:
        raise ValueError(f"labels shape {labels.shape} incompatible with logits {logits.shape}")
    # Legacy returns bf16 log-probabilities for bf16 logits; intentionally compute and return fp32 here.
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1, dtype=torch.float32)
    return log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)


def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    if logits.dim() != 2:
        raise ValueError(f"logits must be 2D, got {logits.shape}")
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    return torch.sum(-probs * log_probs, dim=-1)


def compute_logprobs(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float,
    calculate_entropy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError(f"temperature must be a positive finite float, got {temperature}")
    if logits.is_cuda:
        logits.div_(temperature)
        log_probs = -cross_entropy_loss(logits, labels, inplace_backward=not calculate_entropy)[0]
        entropy = entropy_from_logits(logits) if calculate_entropy else None
        return log_probs, entropy
    scaled = logits / temperature
    log_probs = logprobs_from_logits(scaled, labels)
    entropy = entropy_from_logits(scaled) if calculate_entropy else None
    return log_probs, entropy
