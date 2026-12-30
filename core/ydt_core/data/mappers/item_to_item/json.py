import json

import attrs

from ydt_core.data.item import Item
from ydt_core.data.mappers import MapperConfigProtocol, MapperProtocol


@attrs.define(slots=False)
class LoadJsonMapperConfig(MapperConfigProtocol[Item, Item]):
    key: str = attrs.field(kw_only=True)

    def build_map_fn(self) -> "LoadJsonMapper":
        return LoadJsonMapper(self)


class LoadJsonMapper(MapperProtocol[Item, Item]):
    def __init__(self, config: "LoadJsonMapperConfig"):
        self.config = config

    def __call__(self, item: Item) -> Item:
        item[self.config.key] = json.loads(item[self.config.key])
        return item
