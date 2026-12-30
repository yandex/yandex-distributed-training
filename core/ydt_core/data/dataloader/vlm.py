from collections.abc import Sequence
from typing import Annotated, ClassVar, Never

import attrs
import tyro

from ydt_core.data.batchers.by_total_size_of_samples import (
    BatcherByTotalSizeOfSamplesConfig,
)
from ydt_core.data.item import Item
from ydt_core.data.mappers import MapperConfigProtocol
from ydt_core.data.mappers.item_to_item.renderers import (
    RendererConfigBase,
    RendererConfigRegistry,
)
from ydt_core.data.mappers.item_to_sample.vlm import (
    RendererItemToVLMSampleMapperConfig,
    VLMImageMapperConfig,
)
from ydt_core.data.mappers.sample_list_to_batch.vlm import (
    VLMSampleListToVLMBatchMapperConfig,
)
from ydt_core.data.mappers.sample_to_sample.truncation import fill_truncation_defaults
from ydt_core.data.mappers.sample_to_sample.vlm.position_encoding import (
    VLMPositionEncodingConfig,
)
from ydt_core.data.mappers.sample_to_sample.vlm.truncation import VLMTruncationConfig
from ydt_core.data.vlm.batch import VLMBatch
from ydt_core.data.vlm.sample import VLMSample
from ydt_core.nn.modules import replace_if_missing
from ydt_core.registry import ConfigRegistry

from ._base import DataLoaderConfigBase
from .lm import renderer_item_mappers


def fill_pad_batch_to(
    pad_batch_to: int | None,
    self: "VLMDataLoaderConfigBase",
) -> int | None:
    if pad_batch_to is tyro.MISSING:
        if self.batcher is not tyro.constructors.MISSING_NONPROP and isinstance(
            self.batcher, BatcherByTotalSizeOfSamplesConfig
        ):
            return self.batcher.max_total_sample_size
        return None
    return pad_batch_to


@attrs.define(slots=False)
class VLMDataLoaderConfigBase(DataLoaderConfigBase[VLMSample, VLMBatch]):
    item_to_sample_mapper: VLMImageMapperConfig = attrs.field(kw_only=True)
    sample_list_to_batch_mapper: VLMSampleListToVLMBatchMapperConfig = attrs.field(
        factory=VLMSampleListToVLMBatchMapperConfig
    )

    use_multimodal_encoding: bool = True

    @property
    def image_token_id(self) -> int:
        return self.item_to_sample_mapper.image_token_id

    @property
    def sample_to_sample_mappers(
        self,
    ) -> Sequence[MapperConfigProtocol[VLMSample, VLMSample]]:
        return [
            VLMPositionEncodingConfig[VLMSample](
                use_multimodal_encoding=self.use_multimodal_encoding,
            )
        ]

    @property
    def batch_to_batch_mappers(self) -> list[Never]:
        return []

    pad_batch_to: int | None = attrs.field(
        default=tyro.MISSING,
        converter=attrs.Converter(fill_pad_batch_to, takes_self=True),  # type: ignore[misc, call-overload]
    )

    @pad_batch_to.validator
    def validate_pad_batch_to(
        self, attribute: "attrs.Attribute[int | None]", value: int | None
    ) -> None:
        if value is tyro.MISSING or value is None:
            return
        if self.batcher is not tyro.constructors.MISSING_NONPROP and isinstance(
            self.batcher, BatcherByTotalSizeOfSamplesConfig
        ):
            assert value == self.batcher.max_total_sample_size, (
                "Need to pad exactly to max_total_sample_size"
                f", but got {value} != {self.batcher.max_total_sample_size}."
            )


vlm_dataloader_registry = ConfigRegistry[VLMDataLoaderConfigBase](
    VLMDataLoaderConfigBase,  # type: ignore[type-abstract]
    entry_point_group="ydt.vlm_dataloaders",
)


def fill_renderer_defaults[ConfigT: RendererConfigBase](
    renderer: ConfigT,
    self: "RendererVLMDataLoaderConfig",
) -> ConfigT:
    return replace_if_missing(
        renderer,
        messages_key=self.messages_key,
        tokens_key=self.tokens_key,
        loss_mask_key=self.loss_mask_key,
        multi_modal_data_key=self.multi_modal_data_key,
        use_extra_info_is_train=self._use_extra_info_is_train,
    )


@vlm_dataloader_registry.register
@attrs.define(slots=False)
class RendererVLMDataLoaderConfig(VLMDataLoaderConfigBase):
    type: ClassVar[str] = "Renderer"
    _use_extra_info_is_train: ClassVar[bool] = False

    messages_key: str = "messages"
    tokens_key: str = "tokens"
    loss_mask_key: str = "loss_mask"
    multi_modal_data_key: str = "multi_modal_data"

    renderer: RendererConfigRegistry = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_renderer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    truncation: VLMTruncationConfig | None = attrs.field(
        default=None,
        converter=attrs.Converter(fill_truncation_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    @property
    def item_to_item_mappers(self) -> list[MapperConfigProtocol[Item, Item]]:
        return renderer_item_mappers(
            self.renderer, tokens_key=self.tokens_key, loss_mask_key=self.loss_mask_key
        )

    item_to_sample_mapper: RendererItemToVLMSampleMapperConfig = attrs.field(
        factory=RendererItemToVLMSampleMapperConfig
    )

    @property
    def sample_to_sample_mappers(
        self,
    ) -> Sequence[MapperConfigProtocol[VLMSample, VLMSample]]:
        return [
            *([self.truncation] if self.truncation is not None else []),
            *super().sample_to_sample_mappers,
        ]

    def __attrs_post_init__(self) -> None:
        item_mapper = self.item_to_sample_mapper
        self.item_to_sample_mapper = attrs.evolve(
            item_mapper,
            image_token_id=self.image_token_id
            if item_mapper.image_token_id is tyro.MISSING
            else item_mapper.image_token_id,
        )

    @property
    def vocab_size(self) -> int | None:
        return self.renderer.tokenizer.vocab_size

    @property
    def image_token_id(self) -> int:
        image_token_id = self.renderer.tokenizer.image_token_id
        assert image_token_id is not None
        return image_token_id


type VLMDataLoaderConfigRegistry = Annotated[
    VLMDataLoaderConfigBase, vlm_dataloader_registry.tyro_arg()
]
vlm_dataloader_registry.configure(VLMDataLoaderConfigRegistry)
