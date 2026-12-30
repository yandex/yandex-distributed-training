from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Topology:
    global_rank: int
    world_size: int
    local_world_size: int
    device: torch.device

    @property
    def local_rank(self) -> int:
        return self.global_rank % self.local_world_size

    @property
    def node_rank(self) -> int:
        return self.global_rank // self.local_world_size

    @property
    def node_count(self) -> int:
        return self.world_size // self.local_world_size

    def __post_init__(self) -> None:
        if self.world_size <= 0:
            raise ValueError("world_size must be positive.")
        if not 0 <= self.global_rank < self.world_size:
            raise ValueError("global_rank must be within world_size.")
        if not 0 < self.local_world_size <= self.world_size:
            raise ValueError("local_world_size must be within world_size.")
        if self.world_size % self.local_world_size != 0:
            raise ValueError(
                f"world_size ({self.world_size}) must be divisible by "
                f"local_world_size ({self.local_world_size})."
            )
        if not isinstance(self.device, torch.device):
            raise TypeError("device must be a torch.device.")
        if self.device.index is not None and self.device.index < 0:
            raise ValueError("device index must be non-negative.")
        if self.device.type == "cuda" and self.device.index is None:
            raise ValueError("CUDA device must have an explicit index.")
