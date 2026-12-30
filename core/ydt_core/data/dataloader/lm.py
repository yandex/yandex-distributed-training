from typing import Annotated, ClassVar, Literal, Never

import attrs
import tyro

from ydt_core.data.batch import LMBatch
from ydt_core.data.item import Item
from ydt_core.data.mappers import MapperConfigProtocol
from ydt_core.data.mappers.item_to_item.decode import DecodeBytesMapperConfig
from ydt_core.data.mappers.item_to_item.from_pre_tokenized import (
    FromPreTokenizedMapperConfig,
)
from ydt_core.data.mappers.item_to_item.renderers import (
    RendererConfigBase,
    RendererConfigRegistry,
)
from ydt_core.data.mappers.item_to_item.to_tensor import ToTensorMapperConfig
from ydt_core.data.mappers.item_to_item.tokenizers import (
    TokenizerConfigBase,
    TokenizerConfigRegistry,
)
from ydt_core.data.mappers.item_to_sample.lm import ItemToLMSampleMapperConfig
from ydt_core.data.mappers.sample_list_to_batch.lm import (
    LMSampleListToLMBatchMapperConfig,
)
from ydt_core.data.mappers.sample_to_sample.truncation import (
    TruncationConfig,
    fill_truncation_defaults,
)
from ydt_core.data.sample import LMSample
from ydt_core.nn.modules import replace_if_missing
from ydt_core.registry import ConfigRegistry

from ._base import DataLoaderConfigBase


@attrs.define(slots=False)
class LMDataLoaderConfigBase(DataLoaderConfigBase[LMSample, LMBatch]):
    """Config of a data loader which yields LMBatches from LMSamples."""

    item_to_sample_mapper: ItemToLMSampleMapperConfig = attrs.field(kw_only=True)
    sample_list_to_batch_mapper: LMSampleListToLMBatchMapperConfig = attrs.field(
        factory=LMSampleListToLMBatchMapperConfig
    )


lm_dataloader_registry = ConfigRegistry[LMDataLoaderConfigBase](
    LMDataLoaderConfigBase,  # type: ignore[type-abstract]
    entry_point_group="ydt.lm_dataloaders",
)


def fill_tokenizer_defaults[ConfigT: TokenizerConfigBase](
    tokenizer: ConfigT,
    self: "TokenizerLMDataLoaderConfig",
) -> ConfigT:
    return replace_if_missing(tokenizer, text_key=self.text_key)


@attrs.define(slots=False)
class TokenizerItemToLMSampleMapperConfig(ItemToLMSampleMapperConfig):
    tokens_key: Literal["tokens"] = "tokens"
    bos_id_key: Literal["bos_id"] = "bos_id"


def fill_item_to_sample_mapper_defaults(
    item_to_sample_mapper: TokenizerItemToLMSampleMapperConfig,
    self: "TokenizerLMDataLoaderConfig",
) -> TokenizerItemToLMSampleMapperConfig:
    return replace_if_missing(
        item_to_sample_mapper, add_bos_id_after_split=self.tokenizer.add_bos
    )


@lm_dataloader_registry.register
@attrs.define(slots=False)
class TokenizerLMDataLoaderConfig(LMDataLoaderConfigBase):
    type: ClassVar = "Tokenizer"

    text_key: str = "Text"
    tokenizer: tyro.conf.Suppress[TokenizerConfigRegistry] = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_tokenizer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    item_to_sample_mapper: TokenizerItemToLMSampleMapperConfig = attrs.field(
        factory=TokenizerItemToLMSampleMapperConfig,
        converter=attrs.Converter(  # type: ignore[misc, call-overload]
            fill_item_to_sample_mapper_defaults, takes_self=True
        ),
    )

    @property
    def item_to_item_mappers(self) -> list[MapperConfigProtocol[Item, Item]]:
        return [
            DecodeBytesMapperConfig(key=self.text_key),
            self.tokenizer,
            ToTensorMapperConfig(key="tokens"),
        ]

    @property
    def sample_to_sample_mappers(self) -> list[Never]:
        return []

    @property
    def batch_to_batch_mappers(self) -> list[Never]:
        return []

    @property
    def vocab_size(self) -> int | None:
        return self.tokenizer.vocab_size


@attrs.define(slots=False)
class RendererItemToLMSampleMapperConfig(ItemToLMSampleMapperConfig):
    tokens_key: str = "tokens"
    loss_mask_key: str = "loss_mask"
    add_bos_id_after_split: Literal[False] = False


def renderer_item_mappers(
    renderer: RendererConfigBase,
    *,
    tokens_key: str,
    loss_mask_key: str,
) -> list[MapperConfigProtocol[Item, Item]]:
    return [
        DecodeBytesMapperConfig(key=renderer.messages_key),
        *(
            DecodeBytesMapperConfig(key=key, maybe=True)
            for key in renderer.extra_keys_to_decode
        ),
        renderer,
        ToTensorMapperConfig(key=tokens_key),
        ToTensorMapperConfig(key=loss_mask_key),
    ]


def fill_renderer_defaults[ConfigT: RendererConfigBase](
    renderer: ConfigT,
    self: "RendererLMDataLoaderConfig",
) -> ConfigT:
    return replace_if_missing(
        renderer,
        messages_key=self.messages_key,
        tokens_key=self.tokens_key,
        loss_mask_key=self.loss_mask_key,
        multi_modal_data_key=None,
        use_extra_info_is_train=self._use_extra_info_is_train,
    )


@lm_dataloader_registry.register
@attrs.define(slots=False)
class RendererLMDataLoaderConfig(LMDataLoaderConfigBase):
    type: ClassVar = "Renderer"
    _use_extra_info_is_train: ClassVar[bool] = False

    messages_key: str = "messages"
    tokens_key: str = "tokens"
    loss_mask_key: str = "loss_mask"

    renderer: RendererConfigRegistry = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_renderer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    truncation: TruncationConfig[LMSample] | None = attrs.field(
        default=None,
        converter=attrs.Converter(fill_truncation_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    item_to_sample_mapper: RendererItemToLMSampleMapperConfig = attrs.field(
        factory=RendererItemToLMSampleMapperConfig
    )

    @property
    def item_to_item_mappers(self) -> list[MapperConfigProtocol[Item, Item]]:
        return renderer_item_mappers(
            self.renderer, tokens_key=self.tokens_key, loss_mask_key=self.loss_mask_key
        )

    @property
    def sample_to_sample_mappers(
        self,
    ) -> list[MapperConfigProtocol[LMSample, LMSample]]:
        return [self.truncation] if self.truncation is not None else []

    @property
    def batch_to_batch_mappers(self) -> list[Never]:
        return []

    @property
    def vocab_size(self) -> int | None:
        return self.renderer.tokenizer.vocab_size


@attrs.define(slots=False)
class PreTokenizedItemToLMSampleMapperConfig(ItemToLMSampleMapperConfig):
    tokens_key: Literal["input_tokens"] = "input_tokens"
    labels_key: Literal["labels"] = "labels"
    loss_mask_key: Literal["loss_mask"] = "loss_mask"
    add_bos_id_after_split: bool = False


@lm_dataloader_registry.register
@attrs.define(slots=False)
class PreTokenizedLMDataLoaderConfig(LMDataLoaderConfigBase):
    """Dataset loader for pre-tokenized data.

    Expects two keys in dataset entries:
    - "tokens": list[int]
    - "loss_mask": list[int | bool]
    First token and mask entry is input-only, and last token and mask entry is label-only.
    """

    type: ClassVar = "PreTokenized"

    tokens_key: str = "tokens"
    mask_key: str = "loss_mask"
    item_to_sample_mapper: PreTokenizedItemToLMSampleMapperConfig = attrs.field(
        factory=PreTokenizedItemToLMSampleMapperConfig
    )

    @property
    def item_to_item_mappers(self) -> list[MapperConfigProtocol[Item, Item]]:
        return [
            FromPreTokenizedMapperConfig(
                tokens_key=self.tokens_key, mask_key=self.mask_key
            ),
            ToTensorMapperConfig(key="input_tokens"),
            ToTensorMapperConfig(key="labels"),
            ToTensorMapperConfig(key="loss_mask", dtype="bool"),
        ]

    @property
    def sample_to_sample_mappers(self) -> list[Never]:
        return []

    @property
    def batch_to_batch_mappers(self) -> list[Never]:
        return []


type LMDataLoaderConfigRegistry = Annotated[
    LMDataLoaderConfigBase, lm_dataloader_registry.tyro_arg()
]
lm_dataloader_registry.configure(LMDataLoaderConfigRegistry)
