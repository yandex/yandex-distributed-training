from collections.abc import Callable

import attrs

from ydt_core.data.mappers import MapperConfigProtocol
from ydt_core.data.sample import Sample


@attrs.define(slots=False)
class DummySampleMapperConfig[SampleT: Sample](MapperConfigProtocol[SampleT, SampleT]):
    def build_map_fn(self) -> Callable[[SampleT], SampleT]:
        return lambda x: x


__all__ = [
    "DummySampleMapperConfig",
]
