from collections.abc import Sequence
from typing import Any, cast

import attrs
import tyro

from ydt_core.data.batch import LMBatchBase
from ydt_core.data.dataloader import DataLoaderConfigBase
from ydt_core.data.dataloader.lm import LMDataLoaderConfigRegistry
from ydt_core.data.sample import LMSample
from ydt_core.model import TrainModelCompileConfig
from ydt_core.model.lm import (
    LMTrainModelConfig,
    LMTrainModelConfigRegistry,
    LMTrainModelOptimizationsConfig,
    MTPLMTrainModelConfig,
)
from ydt_core.nn.models.language_model import (
    LanguageModelCompileConfig,
)
from ydt_core.nn.modules import replace_if_missing
from ydt_core.validators import ValidatorConfig

from ._base import TrainerConfigBase, TrainingConfigBase


@attrs.define(slots=False)
class LMTrainingConfig(TrainingConfigBase[LMBatchBase[LMSample]]):
    dataloader: LMDataLoaderConfigRegistry = tyro.constructors.MISSING_NONPROP


@attrs.define(slots=False)
class LMValidatorConfig(ValidatorConfig[LMBatchBase[LMSample]]):
    dataloader: LMDataLoaderConfigRegistry = tyro.constructors.MISSING_NONPROP


def fill_training_dataloader_yt_config[ConfigT: TrainingConfigBase[Any]](
    training: ConfigT, self: TrainerConfigBase[Any, Any]
) -> ConfigT:
    return attrs.evolve(
        training,
        dataloader=replace_if_missing(
            cast("DataLoaderConfigBase[Any, Any]", training.dataloader),
            yt_config=self.yt_config,
        ),
    )


def fill_validator_dataloaders_yt_config[ConfigT: ValidatorConfig[Any]](
    validators: Sequence[ConfigT], self: TrainerConfigBase[Any, Any]
) -> list[ConfigT]:
    return [
        attrs.evolve(
            validator,
            dataloader=replace_if_missing(
                cast("DataLoaderConfigBase[Any, Any]", validator.dataloader),
                yt_config=self.yt_config,
            ),
        )
        for validator in validators
    ]


def validate_vocab_size(
    num_token_embeddings: int,
    dataloaders: Sequence[DataLoaderConfigBase[Any, Any]],
) -> int | None:
    max_vocab_size = max(
        (loader.vocab_size for loader in dataloaders if loader.vocab_size is not None),
        default=None,
    )
    if max_vocab_size is not None and num_token_embeddings < max_vocab_size:
        raise ValueError(
            f"Model num_token_embedding ({num_token_embeddings}) is less than max_vocab_size ({max_vocab_size})."
        )
    return max_vocab_size


@attrs.define
class LMTrainerConfigBase(
    TrainerConfigBase[
        LMBatchBase[LMSample], TrainModelCompileConfig[LanguageModelCompileConfig]
    ]
):
    optimizations: LMTrainModelOptimizationsConfig = attrs.field(
        factory=LMTrainModelOptimizationsConfig,
        validator=TrainerConfigBase.validate_optimizations,
    )
    training: LMTrainingConfig = attrs.field(
        factory=LMTrainingConfig,
        converter=attrs.Converter(fill_training_dataloader_yt_config, takes_self=True),  # type: ignore[misc, call-overload]
    )
    validators: tyro.conf.Suppress[Sequence[LMValidatorConfig]] = attrs.field(
        factory=list,
        converter=attrs.Converter(  # type: ignore[misc, call-overload]
            fill_validator_dataloaders_yt_config, takes_self=True
        ),
    )


@attrs.define
class LMTrainerConfig(LMTrainerConfigBase):
    model: LMTrainModelConfigRegistry = attrs.field(factory=LMTrainModelConfig)

    @model.validator
    def validate_model(
        self,
        attribute: "attrs.Attribute[LMTrainModelConfigRegistry]",
        value: LMTrainModelConfigRegistry,
    ) -> None:
        if isinstance(value, LMTrainModelConfig):
            base = value.base
        elif isinstance(value, MTPLMTrainModelConfig):
            base = value.base.base
        else:
            return
        if base is tyro.constructors.MISSING_NONPROP:
            return
        num_token_embeddings = base.num_token_embeddings
        validate_vocab_size(
            num_token_embeddings,
            (
                self.training.dataloader,
                *(validator.dataloader for validator in self.validators),
            ),
        )
