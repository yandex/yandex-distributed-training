# adopted from https://github.com/pytorch/torchtitan/blob/main/torchtitan/components/lr_scheduler.py
import math
from typing import Literal

import attrs
import tyro

from ._base import LambdaLRGroup, LRSchedulerConfigBase, LRSchedulerProtocol


class LinearWarmupStableDecayLRScheduler(LRSchedulerProtocol):
    """Computes linear warmup followed by stable learning rate for a while, then some type of decay.

    Per LambdaLR requirement, this is accomplished by returning
    a multiplicative factor `curr_adjustment` ranging from 1 to 0
    to adjust the learning rate to create the desired schedule.

    We offer three types of learning rate decay schedules:
    1. `linear`: decays linearly from 1 to 0 over the decay period.
    2. `sqrt`: decays as 1 minus the square root of the decay progress.
    3. `cosine`: follows a cosine curve, decaying according to the values of the half-period of the cosine function.

    If `min_lr_factor` is specified, the decay range is scaled from 1 to `min_lr_factor`
    to ensure the learning rate does not drop below this minimum value.
    """

    decay_steps: int

    def __init__(
        self, config: "LinearWarmupStableDecayLRSchedulerConfig", total_steps: int
    ):
        self.config = config

        if config.warmup_steps is not None:
            self.warmup_steps = config.warmup_steps
        else:
            assert config.warmup_ratio is not None
            self.warmup_steps = int(total_steps * config.warmup_ratio)
        self.decay_steps = (
            int(total_steps * config.decay_ratio)
            if config.decay_ratio is not None
            else total_steps - self.warmup_steps
        )
        self.stable_steps = total_steps - self.warmup_steps - self.decay_steps
        self.warmup_stable_steps = self.warmup_steps + self.stable_steps

    def __call__(self, current_step: int) -> float:
        if current_step < self.warmup_steps:
            # linear warmup
            # The default keeps YDT warmup; opt in to the FSDP numerator.
            if not self.config.warmup_start_at_zero:
                current_step += 1
            assert self.warmup_steps != 0, (
                "warmup_steps must not be zero to reach this branch"
            )
            curr_adjustment = float(current_step / self.warmup_steps)
        elif current_step < self.warmup_stable_steps:
            curr_adjustment = 1.0
        else:
            # 0-indexed step, hence + 1 adjustments
            current_step += 1
            assert self.decay_steps != 0, (
                "decay_steps must not be zero to reach this branch"
            )
            progress = float(current_step - self.warmup_stable_steps) / (
                self.decay_steps + 1
            )

            if self.config.lr_decay_type == "linear":
                curr_adjustment = 1 - progress
            elif self.config.lr_decay_type == "sqrt":
                curr_adjustment = 1 - math.sqrt(progress)
            elif self.config.lr_decay_type == "cosine":
                curr_adjustment = 0.5 * (1.0 + math.cos(math.pi * progress))
            curr_adjustment = (
                self.config.min_lr_factor
                + (1 - self.config.min_lr_factor) * curr_adjustment
            )
        return curr_adjustment


@attrs.define(slots=False)
class LinearWarmupStableDecayLRSchedulerConfig(
    LRSchedulerConfigBase[LinearWarmupStableDecayLRScheduler]
):
    warmup_steps: int | None = tyro.MISSING
    """
    Number of steps for lr scheduler warmup.
    """
    warmup_ratio: float | None = tyro.MISSING
    """
    Portion of total training steps for lr scheduler warmup.
    """
    decay_ratio: float | None = None
    """
    Controls the proportion of the training steps allocated to the learning rate decay phase.
    If `None`, the learning rate will begin decaying immediately after the warmup period.
    Otherwise, the learning rate will remain stable after the warmup period and
    only start decaying during the last `decay_ratio` portion of the total training steps.
    This is known as the Warmup-Stable-Decay (WSD) schedule, as described in https://arxiv.org/abs/2404.06395.
    """
    lr_decay_type: Literal["linear", "sqrt", "cosine"] = "linear"
    """
    Learning rate decay type to use during training:
    - 'linear': linearly decays learning rate from initial to final value
    - 'sqrt': decays learning rate following a 1 minus square root curve
    - 'cosine': smoothly decays learning rate following a cosine curve
    """
    min_lr_factor: float = 0.0
    """
    Min lr ratio for lr scheduler.
    If provided, the range of decay factor is scaled from 1 to `min_lr_factor`
    to ensure the learning rate does not drop below `optimizer.lr * lr_scheduler.min_lr_factor`.
    """

    warmup_start_at_zero: bool = attrs.field(default=False, kw_only=True)
    """Use step / warmup_steps instead of (step + 1) / warmup_steps. Decay is unchanged."""

    def __attrs_post_init__(self) -> None:
        if self.warmup_steps is tyro.MISSING and self.warmup_ratio is tyro.MISSING:
            return
        if self.warmup_steps is not tyro.MISSING and self.warmup_ratio is tyro.MISSING:
            self.warmup_ratio = None
        if self.warmup_ratio is not tyro.MISSING and self.warmup_steps is tyro.MISSING:
            self.warmup_steps = None
        if bool(self.warmup_steps is None) == bool(self.warmup_ratio is None):
            raise ValueError(
                "Either warmup_steps or warmup_ratio field should be specified."
            )

    def build_lr_lambda(self, total_steps: int) -> LinearWarmupStableDecayLRScheduler:
        return LinearWarmupStableDecayLRScheduler(self, total_steps=total_steps)


type LRSchedulerConfig = LinearWarmupStableDecayLRSchedulerConfig


__all__ = [
    "LRSchedulerConfig",
    "LRSchedulerProtocol",
    "LambdaLRGroup",
    "LinearWarmupStableDecayLRSchedulerConfig",
]
