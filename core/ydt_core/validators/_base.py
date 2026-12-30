import abc

import attrs
import tyro
from torch.distributed.checkpoint.stateful import Stateful

from ydt_core.compile import CompileConfig
from ydt_core.data.batch import Batch
from ydt_core.distributed.parallel_dims import ParallelDims
from ydt_core.logging.metrics import MetricsProcessor
from ydt_core.model import TrainModelBase


@attrs.define(slots=False)
class ValidatorConfigBase[BatchT: Batch](abc.ABC):
    name: str = tyro.MISSING
    """Name of the validator."""
    freq: int = tyro.MISSING
    """How often to run validation."""
    model_metrics_freq: int = 1
    """How often to take model metrics."""

    @abc.abstractmethod
    def build_validator[CompileConfigT: CompileConfig](
        self,
        model: TrainModelBase[BatchT, CompileConfigT],
        gradient_accumulation_steps: int,
        parallel_dims: ParallelDims | None,
        metrics_processor: MetricsProcessor,
    ) -> "ValidatorBase[BatchT]": ...


class ValidatorBase[BatchT: Batch](Stateful, abc.ABC):
    def __init__(self, config: ValidatorConfigBase[BatchT]):
        self.config = config

    @abc.abstractmethod
    def validate(self, step: int) -> None: ...

    def should_validate(self, step: int) -> bool:
        return step % self.config.freq == 0

    def close(self) -> None: ...
