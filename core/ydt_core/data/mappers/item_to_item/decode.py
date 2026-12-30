from typing import Any

import attrs

from ydt_core.data.item import Item
from ydt_core.data.mappers import MapperConfigProtocol, MapperProtocol


@attrs.define(slots=False)
class DecodeBytesMapperConfig(MapperConfigProtocol[Item, Item]):
    key: str = attrs.field(kw_only=True)
    maybe: bool = False

    def build_map_fn(self) -> "DecodeBytesMapper":
        return DecodeBytesMapper(self)


class DecodeBytesMapper(MapperProtocol[Item, Item]):
    def __init__(self, config: "DecodeBytesMapperConfig"):
        self.config = config

    def __call__(self, item: Item) -> Item:
        if self.config.maybe and self.config.key not in item:
            return item
        return {**item, self.config.key: decode(item[self.config.key])}


def decode(value: Any) -> Any:
    if isinstance(value, dict):
        return {assert_bytes(k).decode(): decode(v) for k, v in value.items()}
    elif isinstance(value, list):
        return [decode(v) for v in value]
    elif isinstance(value, bytes):
        return value.decode()
    else:
        return value


def assert_bytes(value: Any) -> bytes:
    assert isinstance(value, bytes)
    return value
