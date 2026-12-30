import attrs
import tyro

from ydt_core.lr_scheduler import (
    LinearWarmupStableDecayLRSchedulerConfig,
    LRSchedulerConfig,
)
from ydt_core.model.lm import LMTrainModelConfig
from ydt_core.nn.models.llama3 import Llama3DebugLanguageModelConfig
from ydt_core.optim import OptimizerConfigRegistry
from ydt_core.optim.adam import AdamConfig
from ydt_core.testing.data.dataloader.lm import TestLMDataLoaderConfig
from ydt_core.trainer import fill_num_steps_to_run
from ydt_core.trainer.lm import LMTrainerConfig, LMTrainingConfig


@attrs.define(slots=False)
class TestLMTrainingConfig(LMTrainingConfig):
    dataloader: TestLMDataLoaderConfig = attrs.field(kw_only=True)
    num_steps: int = 15
    num_steps_to_run: int = attrs.field(
        default=tyro.MISSING,
        converter=attrs.Converter(fill_num_steps_to_run, takes_self=True),  # type: ignore[misc, call-overload]
    )
    optimizer: OptimizerConfigRegistry = attrs.field(
        factory=lambda: AdamConfig(lr=0.01)
    )
    lr_scheduler: LRSchedulerConfig = attrs.field(
        factory=lambda: LinearWarmupStableDecayLRSchedulerConfig(warmup_steps=5)
    )


@attrs.define(slots=False)
class TestLMTrainerConfig(LMTrainerConfig):
    model: LMTrainModelConfig = attrs.field(
        factory=lambda: LMTrainModelConfig(base=Llama3DebugLanguageModelConfig())
    )
    training: TestLMTrainingConfig = attrs.field(kw_only=True)
