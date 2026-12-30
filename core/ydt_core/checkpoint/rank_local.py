from typing import Any

import torch.distributed as dist
from torch.distributed.checkpoint.default_planner import DefaultSavePlanner
from torch.distributed.checkpoint.filesystem import FileSystemReader
from torch.distributed.checkpoint.metadata import Metadata
from torch.distributed.checkpoint.planner import SavePlan

_WORLD_SIZE = "__ydt_world_size__"


def _world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


class RankLocalSavePlanner(DefaultSavePlanner):
    def __init__(self) -> None:
        super().__init__(enable_plan_caching=True)
        # Capture the training group before DCP hands the planner to an async worker.
        self.world_size = _world_size()

    def create_global_plan(
        self, all_plans: list[SavePlan]
    ) -> tuple[list[SavePlan], Metadata]:
        plans, metadata = super().create_global_plan(all_plans)
        metadata.planner_data[_WORLD_SIZE] = self.world_size
        return plans, metadata


class WorldSizeCheckingReader(FileSystemReader):
    def set_up_storage_reader(
        self, metadata: Metadata, is_coordinator: bool, *args: Any, **kwargs: Any
    ) -> None:
        super().set_up_storage_reader(metadata, is_coordinator, *args, **kwargs)
        if self.use_collectives:
            return

        saved = (metadata.planner_data or {}).get(_WORLD_SIZE)
        if saved is None:
            raise ValueError(
                "Missing world_size in rank-local DCP metadata. "
                "Cannot safely load a checkpoint saved with use_collectives=False."
            )
        current = _world_size()
        if saved != current:
            raise ValueError(
                "A checkpoint saved with use_collectives=False requires "
                f"the same world_size (saved={saved}, current={current})."
            )
