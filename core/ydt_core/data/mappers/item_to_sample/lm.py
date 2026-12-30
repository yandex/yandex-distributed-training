import attrs
import torch
import tyro

from ydt_core.data.item import (
    YDT_INDEX_KEY,
    YDT_SOURCE_INDEX_KEY,
    YDT_SOURCE_TAGS_KEY,
    Item,
)
from ydt_core.data.mappers import MapperConfigProtocol, MapperProtocol
from ydt_core.data.sample import LMSample


@attrs.define(slots=False)
class ItemToLMSampleMapperConfig(MapperConfigProtocol[Item, LMSample]):
    tokens_key: str = attrs.field(kw_only=True)
    labels_key: str | None = None
    loss_mask_key: str | None = None
    per_token_loss_weights_key: str | None = None
    add_bos_id_after_split: bool = tyro.MISSING
    bos_id_key: str | None = None

    def build_map_fn(self) -> "ItemToLMSampleMapper":
        return ItemToLMSampleMapper(self)


class ItemToLMSampleMapper(MapperProtocol[Item, LMSample]):
    def __init__(self, config: ItemToLMSampleMapperConfig):
        self.config = config

    def __call__(self, item: Item) -> LMSample:
        return LMSample(
            input_ids=(
                input_ids := (
                    item[self.config.tokens_key]
                    if self.config.labels_key is not None
                    else item[self.config.tokens_key][:-1]
                )
            ),
            labels=(
                item[self.config.labels_key]
                if self.config.labels_key is not None
                else item[self.config.tokens_key][1:]
            ),
            position_indices=torch.arange(len(input_ids)),
            bos_id=(
                (
                    item[self.config.bos_id_key]
                    if self.config.bos_id_key is not None
                    else input_ids[0].item()
                )
                if self.config.add_bos_id_after_split
                else None
            ),
            per_token_loss_weights=(
                item.get(self.config.per_token_loss_weights_key)
                if self.config.per_token_loss_weights_key is not None
                else None
            ),
            loss_mask=(
                (loss_mask if self.config.labels_key is not None else loss_mask[1:])
                if (
                    self.config.loss_mask_key is not None
                    and (loss_mask := item.get(self.config.loss_mask_key)) is not None
                )
                else None
            ),
            index=item[YDT_INDEX_KEY],
            source_index=item[YDT_SOURCE_INDEX_KEY],
            source_tags=item[YDT_SOURCE_TAGS_KEY],
        )


__all__ = [
    "ItemToLMSampleMapperConfig",
]
