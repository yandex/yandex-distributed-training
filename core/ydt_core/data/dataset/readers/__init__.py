from typing import Annotated

from ydt_core.registry import ConfigRegistry

from ._base import (
    MultiSourceReaderConfigProtocol,
    ReaderOrder,
    SingleSourceReaderConfigProtocol,
    YTTableReaderConfigBase,
)
from .yt import YTReaderConfig

reader_registry = ConfigRegistry[YTTableReaderConfigBase](
    YTTableReaderConfigBase,  # type: ignore[type-abstract]
    entry_point_group="ydt.readers",
)
reader_registry.register(YTReaderConfig)

type ReaderConfigRegistry = Annotated[
    YTTableReaderConfigBase, reader_registry.tyro_arg()
]
reader_registry.configure(ReaderConfigRegistry)

__all__ = [
    "MultiSourceReaderConfigProtocol",
    "ReaderConfigRegistry",
    "ReaderOrder",
    "SingleSourceReaderConfigProtocol",
    "YTTableReaderConfigBase",
    "reader_registry",
]
