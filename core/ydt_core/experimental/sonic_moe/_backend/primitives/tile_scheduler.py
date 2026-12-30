# Moved to the local package namespace. See ../licenses/NOTICE.md.
# Copyright (c) 2025, Tri Dao.
# ruff: noqa: I001, UP045
# mypy: disable-error-code="name-defined"

from typing import NamedTuple, Optional
from enum import IntEnum

import cutlass
import cutlass.cute as cute
from cutlass import Int32

from .arguments import mlir_namedtuple


class RasterOrderOption(IntEnum):
    AlongM = 0
    AlongN = 1
    Heuristic = 2  # Pick AlongM if tiles_n > tiles_m, else AlongN


class RasterOrder(IntEnum):
    AlongM = 0
    AlongN = 1


class PersistenceMode(IntEnum):
    NONE = 0
    STATIC = 1
    DYNAMIC = 2
    CLC = 3


@mlir_namedtuple
class TileSchedulerOptions(NamedTuple):
    max_active_clusters: Int32
    raster_order: cutlass.Constexpr[RasterOrderOption] = RasterOrderOption.Heuristic
    max_swizzle_size: Int32 = Int32(8)
    tile_count_semaphore: Optional[cute.Pointer] = None
    batch_idx_permute: Optional[cute.Tensor] = None
