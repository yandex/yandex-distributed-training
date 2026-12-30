from collections.abc import Callable
from typing import Protocol


class MapperProtocol[X, T](Protocol):
    def __init__(self, config: "MapperConfigProtocol[X, T]"): ...

    def __call__(self, item: X) -> T: ...


class MapperConfigProtocol[X, T](Protocol):
    def build_map_fn(self) -> Callable[[X], T]: ...
