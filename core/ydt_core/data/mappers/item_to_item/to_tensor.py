from typing import Literal

import attrs
import torch

from ydt_core.data.item import Item
from ydt_core.data.mappers import MapperConfigProtocol, MapperProtocol
from ydt_core.dtype import TORCH_DTYPE_MAP


class ToTensorMapper(MapperProtocol[Item, Item]):
    def __init__(self, config: "ToTensorMapperConfig"):
        self.config = config

    def __call__(self, item: Item) -> Item:
        if not self.config.maybe or self.config.key in item:
            item[self.config.key] = torch.tensor(
                item[self.config.key],
                dtype=(
                    TORCH_DTYPE_MAP[self.config.dtype]
                    if self.config.dtype is not None
                    else None
                ),
            )
        return item


@attrs.define(slots=False)
class ToTensorMapperConfig(MapperConfigProtocol[Item, Item]):
    key: str = attrs.field(kw_only=True)
    maybe: bool = attrs.field(default=False)
    dtype: Literal["bool"] | None = None

    def build_map_fn(self) -> ToTensorMapper:
        return ToTensorMapper(self)
