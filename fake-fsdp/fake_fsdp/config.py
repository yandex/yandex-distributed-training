import math
from dataclasses import dataclass
from typing import Literal

from ._api import MixedPrecisionPolicy as MixedPrecisionPolicy


@dataclass(frozen=True)
class LinkProfile:
    """Effective bytes/sec: NVLink per GPU, InfiniBand per port (one port per GPU)."""

    all_gather_bandwidth_bytes_per_sec: float
    reduce_scatter_bandwidth_bytes_per_sec: float
    all_gather_latency_sec: float = 0.0
    reduce_scatter_latency_sec: float = 0.0

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            minimum_valid = value > 0 if "bandwidth" in name else value >= 0
            if isinstance(value, bool) or not math.isfinite(value) or not minimum_valid:
                raise ValueError(f"Invalid {name}: {value}")


@dataclass(frozen=True)
class FakeFSDPConfig:
    fake_fsdp_size: int
    nvlink: LinkProfile
    infiniband: LinkProfile
    gpus_per_host: int = 8
    seed: int = 0
    collective_backend: Literal["none", "nccl", "yccl"] = "none"

    def __post_init__(self) -> None:
        if self.collective_backend not in ("none", "nccl", "yccl"):
            raise ValueError("collective_backend must be none, nccl, or yccl")
        for name in ("fake_fsdp_size", "gpus_per_host"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if (
            self.fake_fsdp_size > self.gpus_per_host
            and self.fake_fsdp_size % self.gpus_per_host
        ):
            raise ValueError(
                "Multi-host fake_fsdp_size must contain whole uniform hosts"
            )
