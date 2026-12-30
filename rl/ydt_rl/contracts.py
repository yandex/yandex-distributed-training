from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol, Self

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    import torch

    from ydt_rl.batch import PolicyBatch


class EntropyMode(StrEnum):
    NONE = "none"
    METRIC = "metric"
    LOSS = "loss"


@dataclass(frozen=True)
class PolicyOutput:
    log_probs: torch.Tensor
    entropy: torch.Tensor | None = None
    mtp_token_loss: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.log_probs.dim() != 1:
            raise ValueError(f"log_probs must be 1D, got {self.log_probs.shape}")
        if self.entropy is not None and self.entropy.shape != self.log_probs.shape:
            raise ValueError(f"entropy shape {self.entropy.shape} != log_probs shape {self.log_probs.shape}")
        if self.mtp_token_loss is not None and self.mtp_token_loss.shape != self.log_probs.shape:
            raise ValueError(
                f"mtp_token_loss shape {self.mtp_token_loss.shape} != log_probs shape {self.log_probs.shape}"
            )


class LossBatch(Protocol):
    @property
    def batch_size(self) -> int: ...

    def select(self, sample_indices: Sequence[int]) -> Self: ...


@dataclass(frozen=True)
class ActorAccumulationContext:
    microbatch_samples: int
    mini_batch_samples: int
    microbatch_count: int

    def __post_init__(self) -> None:
        if self.microbatch_samples <= 0:
            raise ValueError("microbatch_samples must be positive")
        if self.mini_batch_samples <= 0:
            raise ValueError("mini_batch_samples must be positive")
        if self.microbatch_samples > self.mini_batch_samples:
            raise ValueError("microbatch_samples cannot exceed mini_batch_samples")
        if self.microbatch_count <= 0:
            raise ValueError("microbatch_count must be positive")


@dataclass(frozen=True)
class ActorLossResult:
    loss: torch.Tensor
    metrics: Mapping[str, float | torch.Tensor]
    backward_scale: float

    def __post_init__(self) -> None:
        if self.loss.dim() != 0:
            raise ValueError(f"loss must be scalar, got {self.loss.shape}")
        if not self.loss.requires_grad:
            raise ValueError("loss must require gradients")
        if not math.isfinite(self.backward_scale) or self.backward_scale <= 0:
            raise ValueError("backward_scale must be a positive finite float")


class ActorLossCallback(Protocol):
    def __call__(
        self,
        output: PolicyOutput,
        loss_batch: LossBatch,
        accumulation: ActorAccumulationContext,
        /,
    ) -> ActorLossResult: ...


@dataclass(frozen=True)
class ActorOptimizerStep:
    policy_batch: PolicyBatch
    loss_batch: LossBatch

    def __post_init__(self) -> None:
        if self.policy_batch.batch_size != self.loss_batch.batch_size:
            raise ValueError(
                f"policy batch size {self.policy_batch.batch_size} "
                f"!= loss batch size {self.loss_batch.batch_size}"
            )


@dataclass(frozen=True)
class ActorUpdateRequest:
    """Single-pass actor update input.

    ``steps`` is consumed exactly once by ``ActorPolicy.update``. Callers must
    not reuse it after a successful or failed update.
    """

    steps: Iterator[ActorOptimizerStep]
    temperature: float
    entropy: EntropyMode = EntropyMode.METRIC

    def __post_init__(self) -> None:
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be a positive finite float")


@dataclass(frozen=True)
class ActorMicrobatchMetrics:
    metrics: Mapping[str, float | torch.Tensor]
    sample_count: int
    backward_scale: float

    def __post_init__(self) -> None:
        if self.sample_count <= 0:
            raise ValueError("sample_count must be positive")
        if not math.isfinite(self.backward_scale) or self.backward_scale <= 0:
            raise ValueError("backward_scale must be a positive finite float")


@dataclass(frozen=True)
class ActorUpdateResult:
    microbatch_metrics: tuple[ActorMicrobatchMetrics, ...]
    gradient_norms: tuple[float, ...]
    optimizer_steps: int
    scheduler_advanced: bool
    optimizer_step_learning_rates: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.optimizer_steps <= 0:
            raise ValueError("optimizer_steps must be positive")
        if len(self.gradient_norms) != self.optimizer_steps:
            raise ValueError("gradient_norms must contain one value per optimizer step")
        if not self.scheduler_advanced:
            raise ValueError("a successful actor update must advance the scheduler")
        if not self.optimizer_step_learning_rates:
            raise ValueError("optimizer_step_learning_rates must contain at least one rate")
        if any(not math.isfinite(rate) or rate < 0 for rate in self.optimizer_step_learning_rates):
            raise ValueError("each optimizer step learning rate must be a non-negative finite float")
