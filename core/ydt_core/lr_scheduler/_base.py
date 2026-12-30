import abc
from collections.abc import Sequence
from typing import Any, Protocol

import attrs
import torch
from torch.optim.lr_scheduler import LambdaLR


class LRSchedulerProtocol(Protocol):
    def __call__(self, current_step: int) -> float: ...


@attrs.define(slots=False)
class LambdaLRGroup:
    """One LR schedule applied to several optimizers (same ``lr_lambda`` for each)."""

    schedulers: list[LambdaLR]

    def step(self) -> None:
        for s in self.schedulers:
            s.step()

    def get_last_lr(self) -> list[float]:
        out: list[float] = []
        for s in self.schedulers:
            out.extend(float(lr) for lr in s.get_last_lr())
        return out

    def state_dict(self) -> dict[str, Any]:
        return {"schedulers": [s.state_dict() for s in self.schedulers]}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        for s, sd in zip(self.schedulers, state_dict["schedulers"], strict=True):
            s.load_state_dict(sd)


@attrs.define(slots=False)
class LRSchedulerConfigBase[LRSchedulerT: LRSchedulerProtocol](abc.ABC):
    @abc.abstractmethod
    def build_lr_lambda(self, total_steps: int) -> LRSchedulerT: ...

    def build_lr_scheduler[OptimizerT: torch.optim.Optimizer](
        self,
        optimizer: OptimizerT,
        total_steps: int,
    ) -> LambdaLR:
        return LambdaLR(optimizer, self.build_lr_lambda(total_steps))

    def build_lr_scheduler_group(
        self,
        optimizers: Sequence[torch.optim.Optimizer],
        total_steps: int,
    ) -> LambdaLRGroup:
        lr_lambda = self.build_lr_lambda(total_steps)
        return LambdaLRGroup(
            [LambdaLR(opt, lr_lambda) for opt in optimizers],
        )
