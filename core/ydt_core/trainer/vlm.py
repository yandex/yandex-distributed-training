from collections.abc import Sequence

import attrs
import tyro

from ydt_core.data.dataloader.vlm import VLMDataLoaderConfigRegistry
from ydt_core.data.mappers.item_to_sample.vlm import VLMImageMapperConfig
from ydt_core.data.vlm.batch import VLMBatch
from ydt_core.model import TrainModelCompileConfig
from ydt_core.model.vlm import (
    MTPVLMTrainModelConfig,
    VLMTrainModelConfig,
    VLMTrainModelConfigRegistry,
    VLMTrainModelOptimizationsConfig,
)
from ydt_core.nn.models.language_model import LanguageModelCompileConfig
from ydt_core.nn.models.vlm.base import VLMConfig
from ydt_core.validators import ValidatorConfig

from ._base import TrainerConfigBase, TrainingConfigBase
from .lm import (
    fill_training_dataloader_yt_config,
    fill_validator_dataloaders_yt_config,
    validate_vocab_size,
)


def validate_adapter_merge_size(model: VLMConfig, mapper: VLMImageMapperConfig) -> None:
    if (
        model is tyro.constructors.MISSING_NONPROP
        or model.adapter is tyro.constructors.MISSING_NONPROP
    ):
        return
    if mapper.adapter_merge_size != model.adapter.spatial_merge_size:
        raise ValueError(
            f"item_to_sample_mapper.adapter_merge_size ({mapper.adapter_merge_size}) "
            f"must match model.adapter.spatial_merge_size ({model.adapter.spatial_merge_size})"
        )


@attrs.define(slots=False)
class VLMTrainingConfig(TrainingConfigBase[VLMBatch]):
    dataloader: VLMDataLoaderConfigRegistry = tyro.constructors.MISSING_NONPROP


@attrs.define(slots=False)
class VLMValidatorConfig(ValidatorConfig[VLMBatch]):
    dataloader: VLMDataLoaderConfigRegistry = attrs.field(kw_only=True)


@attrs.define(slots=False)
class VLMTrainerConfigBase(
    TrainerConfigBase[VLMBatch, TrainModelCompileConfig[LanguageModelCompileConfig]]
):
    optimizations: VLMTrainModelOptimizationsConfig = attrs.field(
        factory=VLMTrainModelOptimizationsConfig,
        validator=TrainerConfigBase.validate_optimizations,
    )
    training: VLMTrainingConfig = attrs.field(
        factory=VLMTrainingConfig,
        converter=attrs.Converter(fill_training_dataloader_yt_config, takes_self=True),  # type: ignore[misc, call-overload]
    )
    validators: tyro.conf.Suppress[Sequence[VLMValidatorConfig]] = attrs.field(
        factory=list,
        converter=attrs.Converter(  # type: ignore[misc, call-overload]
            fill_validator_dataloaders_yt_config, takes_self=True
        ),
    )

    def _dataloaders(self) -> list[VLMDataLoaderConfigRegistry]:
        loaders = []
        if self.training.dataloader is not tyro.constructors.MISSING_NONPROP:
            loaders.append(self.training.dataloader)
        loaders.extend(validator.dataloader for validator in self.validators)
        return loaders

    def __attrs_post_init__(self) -> None:
        super().__attrs_post_init__()
        vision_balancing = self.optimizations.vision_balancing is not None
        for dataloader in self._dataloaders():
            dataloader.sample_list_to_batch_mapper.set_vision_balancing(
                vision_balancing
            )


@attrs.define(slots=False)
class VLMTrainerConfig(VLMTrainerConfigBase):
    model: VLMTrainModelConfigRegistry = attrs.field(factory=VLMTrainModelConfig)

    @model.validator
    def validate_model(
        self,
        attribute: "attrs.Attribute[VLMTrainModelConfigRegistry]",
        value: VLMTrainModelConfigRegistry,
    ) -> None:
        base = (
            value.base.base if isinstance(value, MTPVLMTrainModelConfig) else value.base
        )
        if base is tyro.constructors.MISSING_NONPROP:
            return
        dataloaders = self._dataloaders()
        for dataloader in dataloaders:
            validate_adapter_merge_size(base, dataloader.item_to_sample_mapper)
        max_vocab_size = validate_vocab_size(
            base.language_model.num_token_embeddings, dataloaders
        )
        if (
            max_vocab_size is None
            or self.training.dataloader is tyro.constructors.MISSING_NONPROP
        ):
            return

        dataloader_image_token_id = self.training.dataloader.image_token_id
        assert base.image_token_id == dataloader_image_token_id, (
            f"image_token_id mismatch: model has {base.image_token_id} "
            f"but item_to_sample_mapper has {dataloader_image_token_id}"
        )
