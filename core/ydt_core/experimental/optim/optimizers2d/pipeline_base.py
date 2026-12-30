import dataclasses

from torch.optim.optimizer import Optimizer


@dataclasses.dataclass(frozen=True)
class DistributedAllToAllStepParams:
    lr: float
    weight_decay: float

    @property
    def decay_factor(self) -> float:
        return 1 - self.lr * self.weight_decay


class DistributedAllToAllOptimizer(Optimizer):
    """Compatibility base for paired optimizers; execution belongs to a backend."""
