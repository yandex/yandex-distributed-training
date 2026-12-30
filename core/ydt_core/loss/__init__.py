import cattrs
from cattrs.strategies import configure_tagged_union

from ._base import (
    FusedLossModuleBase,
    LossConfigBase,
    LossModuleBase,
)
from .auto_chunked_fused_cross_entropy import AutoChunkedFusedCrossEntropyLossConfig
from .chunked_flash_cross_entropy import ChunkedFlashCrossEntropyLossConfig
from .cross_entropy import CrossEntropyLossConfig
from .liger_fused_cross_entropy import LigerFusedCrossEntropyLossConfig
from .memory_efficient_cross_entropy import MemoryEfficientCrossEntropyLossConfig

type LossConfig = (
    CrossEntropyLossConfig
    | MemoryEfficientCrossEntropyLossConfig
    | LigerFusedCrossEntropyLossConfig
    | AutoChunkedFusedCrossEntropyLossConfig
    | ChunkedFlashCrossEntropyLossConfig
)

configure_tagged_union(
    LossConfig,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
)

__all__ = [
    "FusedLossModuleBase",
    "LossConfig",
    "LossConfigBase",
    "LossModuleBase",
]
