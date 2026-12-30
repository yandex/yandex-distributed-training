from collections.abc import Callable

import attrs

from ydt_core.data.batch import Batch
from ydt_core.data.mappers import MapperConfigProtocol


@attrs.define(slots=False)
class DummyBatchMapperConfig[BatchT: Batch](MapperConfigProtocol[BatchT, BatchT]):
    def build_map_fn(self) -> Callable[[BatchT], BatchT]:
        return lambda x: x


__all__ = [
    "DummyBatchMapperConfig",
]
