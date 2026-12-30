from __future__ import annotations

from typing import TYPE_CHECKING

from .base import ScheduleOrderingStrategy
from .overlap import overlap_bwd_fwd_tasks, priority_sort

if TYPE_CHECKING:
    from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders.task_types import (
        ScheduleTask,
    )


class ZeroBubbleOrderingStrategy(ScheduleOrderingStrategy):
    @property
    def name(self) -> str:
        return "zero_bubble"

    def order(  # noqa: PLR0912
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
        schedule: list[list[ScheduleTask]] = [[] for _ in range(pp_size)]
        for rank in range(pp_size):
            s = schedule[rank]
            num_initial_forwards = min(2 * (pp_size - rank) - 1, mbs)
            for i in range(min(num_initial_forwards, mbs)):
                if fwd_tasks[rank]:
                    s.extend(fwd_tasks[rank][i])
            for i in range(mbs - num_initial_forwards):
                bwd_mb_idx = i
                fwd_mb_idx = i + num_initial_forwards
                if bwd_tasks[rank] and fwd_tasks[rank] and overlap_ep:
                    s.extend(
                        overlap_bwd_fwd_tasks(
                            bwd_tasks[rank][bwd_mb_idx], fwd_tasks[rank][fwd_mb_idx]
                        )
                    )
                else:
                    if bwd_tasks[rank]:
                        s.extend(bwd_tasks[rank][bwd_mb_idx])
                    if fwd_tasks[rank]:
                        s.extend(fwd_tasks[rank][fwd_mb_idx])
                if gradw_tasks[rank] and gradw_tasks[rank][bwd_mb_idx]:
                    s.extend(gradw_tasks[rank][bwd_mb_idx])
            for i in range(min(num_initial_forwards, mbs)):
                bwd_mb_idx = mbs - num_initial_forwards + i
                if bwd_mb_idx < mbs:
                    if bwd_tasks[rank]:
                        s.extend(bwd_tasks[rank][bwd_mb_idx])
                    if gradw_tasks[rank] and gradw_tasks[rank][bwd_mb_idx]:
                        s.extend(gradw_tasks[rank][bwd_mb_idx])
        priority_sort(schedule)
        return schedule
