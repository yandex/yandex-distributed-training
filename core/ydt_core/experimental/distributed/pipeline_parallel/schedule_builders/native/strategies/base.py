from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders.task_types import (
        ScheduleTask,
    )


class ScheduleOrderingStrategy(ABC):
    """Order ``[rank][microbatch][task]`` blocks onto ``pp_size`` ranks."""

    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def order(
        self,
        *,
        fwd_tasks: list[list[list[ScheduleTask]]],
        bwd_tasks: list[list[list[ScheduleTask]]],
        gradw_tasks: list[list[list[ScheduleTask]]],
        mbs: int,
        pp_size: int,
        overlap_ep: bool = False,
        overlap_ep_recompute: bool = False,
    ) -> list[list[ScheduleTask]]:
        raise NotImplementedError
