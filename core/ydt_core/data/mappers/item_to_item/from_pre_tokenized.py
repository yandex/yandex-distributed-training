import attrs

from ydt_core.data.item import Item
from ydt_core.data.mappers import MapperConfigProtocol, MapperProtocol


class FromPreTokenizedMapper(MapperProtocol[Item, Item]):
    def __init__(self, config: "FromPreTokenizedMapperConfig"):
        self.config = config

    def __call__(self, item: Item) -> Item:
        tokens = item[self.config.tokens_key]
        mask = item[self.config.mask_key]
        assert len(tokens) == len(mask)
        assert not mask[0]
        item["input_tokens"] = tokens[:-1]
        item["loss_mask"] = mask[1:]
        item["labels"] = tokens[1:]
        return item


@attrs.define(slots=False)
class FromPreTokenizedMapperConfig(MapperConfigProtocol[Item, Item]):
    tokens_key: str = attrs.field(kw_only=True)
    mask_key: str = attrs.field(kw_only=True)

    def build_map_fn(self) -> FromPreTokenizedMapper:
        return FromPreTokenizedMapper(self)
