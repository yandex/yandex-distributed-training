from dataclasses import dataclass
from typing import Literal

from .config import FakeFSDPConfig

Collective = Literal["all_gather", "reduce_scatter"]


@dataclass(frozen=True)
class ParamSlice:
    full_offset: int
    full_numel: int
    param_offset: int
    local_numel: int


@dataclass(frozen=True)
class ShardLayout:
    physical_rank: int
    slot: int
    padded_numel: int
    shard_numel: int
    parameters: tuple[ParamSlice, ...]


def build_shard_layout(
    numels: list[int], fake_fsdp_size: int, physical_rank: int, shard_alignment: int = 8
) -> ShardLayout:
    for name, value, minimum in (
        ("fake_fsdp_size", fake_fsdp_size, 1),
        ("physical_rank", physical_rank, 0),
        ("shard_alignment", shard_alignment, 1),
    ):
        if type(value) is not int or value < minimum:
            raise ValueError(f"Invalid {name}: {value}")
    if any(type(n) is not int or n < 0 for n in numels):
        raise ValueError("Parameter sizes must be nonnegative integers")
    alignment = fake_fsdp_size * shard_alignment
    padded = (sum(numels) + alignment - 1) // alignment * alignment
    shard = padded // fake_fsdp_size
    slot = physical_rank % fake_fsdp_size
    start, end = slot * shard, (slot + 1) * shard
    offset = 0
    slices = []
    for numel in numels:
        overlap_start = max(start, offset)
        overlap_end = min(end, offset + numel)
        length = max(0, overlap_end - overlap_start)
        local_offset = min(numel, max(0, start - offset))
        slices.append(ParamSlice(offset, numel, local_offset, length))
        offset += numel
    return ShardLayout(physical_rank, slot, padded, shard, tuple(slices))


@dataclass(frozen=True)
class CollectiveEstimate:
    nvlink_bytes_per_gpu: float
    infiniband_bytes_per_port: float
    nvlink_seconds: float
    infiniband_seconds: float

    @property
    def seconds(self) -> float:
        return self.nvlink_seconds + self.infiniband_seconds


def estimate_collective_phases(
    kind: Collective, padded_bytes: int, config: FakeFSDPConfig
) -> CollectiveEstimate:
    if kind not in ("all_gather", "reduce_scatter"):
        raise ValueError(f"Unknown collective: {kind}")
    if type(padded_bytes) is not int or padded_bytes < 0:
        raise ValueError("padded_bytes must be a nonnegative integer")
    gpus = min(config.fake_fsdp_size, config.gpus_per_host)
    hosts = config.fake_fsdp_size // gpus
    nv_bytes = padded_bytes * (gpus - 1) / gpus
    # Stripe the inter-host payload across one port per participating GPU.
    ib_bytes = padded_bytes / gpus * (hosts - 1) / hosts
    times = []
    for peers, volume, profile in (
        (gpus, nv_bytes, config.nvlink),
        (hosts, ib_bytes, config.infiniband),
    ):
        times.append(
            getattr(profile, f"{kind}_latency_sec")
            + volume / getattr(profile, f"{kind}_bandwidth_bytes_per_sec")
            if peers > 1 and padded_bytes
            else 0.0
        )
    return CollectiveEstimate(nv_bytes, ib_bytes, *times)


def estimate_collective_seconds(
    kind: Collective, padded_bytes: int, config: FakeFSDPConfig
) -> float:
    return estimate_collective_phases(kind, padded_bytes, config).seconds
