"""Offline GEMM rules for Hopper and Blackwell; no runtime tuning."""

from dataclasses import dataclass
from functools import lru_cache

import torch


@dataclass(frozen=True)
class GemmConfig:
    tile_m: int
    tile_n: int
    cluster_m: int
    cluster_n: int


# (tile_M, tile_N, milliseconds per wave at K=129152), measured on B300.
DX_TILES = (
    (128, 64, 0.258879989),
    (128, 128, 0.377647996),
    (128, 256, 0.661375999),
    (256, 128, 0.314303994),
    (256, 256, 0.607136011),
)
DX_REFERENCE_K = 129152
ACTIVE_CLUSTERS = {128: 148, 256: 74}
SPLIT_OVERHEAD_MS = 0.0275


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def blackwell_config(stage: str, rows: int, hidden: int, vocab: int) -> tuple[GemmConfig, int]:
    if stage in ("projection", "recompute"):
        blocks = ceil_div(rows, 128)
        config = GemmConfig(128, 256, 1, 2) if blocks <= 9 and blocks % 2 else GemmConfig(256, 256, 2, 1)
        return config, 1
    if stage == "dw":
        return GemmConfig(256, 256, 2, 1), 1

    def score(choice: tuple[tuple[int, int, float], int]) -> tuple[float, int]:
        (tm, tn, wave_ms), split = choice
        tiles = ceil_div(rows, tm) * ceil_div(hidden, tn)
        waves = ceil_div(tiles * split, ACTIVE_CLUSTERS[tm])
        cost = wave_ms * (vocab / DX_REFERENCE_K) / split
        cost += SPLIT_OVERHEAD_MS * (1 - 1 / split)
        return waves * cost, split

    (tm, tn, _), split = min(((tile, split) for tile in DX_TILES for split in (1, 2, 4, 8)), key=score)
    return GemmConfig(tm, tn, tm // 128, 1), split


def hopper_config(stage: str, rows: int, hidden: int, vocab: int) -> tuple[GemmConfig, int]:
    # H100 measurements: split the long dX reduction only when its grid is small.
    if stage == "dx":
        tiles = ceil_div(rows, 128) * ceil_div(hidden, 256)
        if tiles <= 64:
            return GemmConfig(128, 256, 1, 1), 4 if tiles <= 32 else 2
    return GemmConfig(128, 256, 2 if rows >= 256 else 1, 1), 1


@lru_cache(maxsize=16384)
def select_gemm(
    stage: str,
    rows: int,
    hidden: int,
    vocab: int,
    device_index: int | None,
) -> tuple[GemmConfig, int]:
    """Return (tile/cluster config, split-K) for the actual tensor dimensions."""
    if stage not in ("projection", "recompute", "dx", "dw"):
        raise ValueError(f"Unknown GEMM stage: {stage!r}")
    architecture = torch.cuda.get_device_capability(device_index)[0]
    if architecture == 9:
        return hopper_config(stage, rows, hidden, vocab)
    if architecture == 10:
        return blackwell_config(stage, rows, hidden, vocab)
    return GemmConfig(128, 256, 1, 1), 1
