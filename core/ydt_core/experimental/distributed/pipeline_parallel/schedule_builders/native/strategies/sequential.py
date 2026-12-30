from __future__ import annotations

from typing import TYPE_CHECKING

from .base import ScheduleOrderingStrategy
from .overlap import overlap_same_direction_tasks, schedule_bwd_mb_overlap_ep_recompute

if TYPE_CHECKING:
    from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders.task_types import (
        ScheduleTask,
    )


class SequentialOrderingStrategy(ScheduleOrderingStrategy):
    @property
    def name(self) -> str:
        return "sequential"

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
        assert not (overlap_ep and overlap_ep_recompute), (
            "overlap_ep and overlap_ep_recompute cannot both be True"
        )
        schedule: list[list[ScheduleTask]] = [[] for _ in range(pp_size)]
        for rank in range(pp_size):
            if overlap_ep:
                self._extend_overlapped(schedule[rank], fwd_tasks[rank], None, mbs)
                self._extend_overlapped(
                    schedule[rank],
                    bwd_tasks[rank],
                    gradw_tasks[rank] if gradw_tasks[rank] else None,
                    mbs,
                )
            elif overlap_ep_recompute:
                for mb_idx in range(mbs):
                    schedule[rank].extend(fwd_tasks[rank][mb_idx])
                gradw = gradw_tasks[rank] if gradw_tasks[rank] else None
                for mb_idx in range(mbs):
                    schedule[rank].extend(
                        schedule_bwd_mb_overlap_ep_recompute(bwd_tasks[rank][mb_idx])
                    )
                    if gradw is not None and gradw[mb_idx]:
                        schedule[rank].extend(gradw[mb_idx])
            else:
                for mb_idx in range(mbs):
                    schedule[rank].extend(fwd_tasks[rank][mb_idx])
                for mb_idx in range(mbs):
                    schedule[rank].extend(bwd_tasks[rank][mb_idx])
                    if gradw_tasks[rank] and gradw_tasks[rank][mb_idx]:
                        schedule[rank].extend(gradw_tasks[rank][mb_idx])
        return schedule

    @staticmethod
    def _extend_overlapped(
        out: list[ScheduleTask],
        tasks_per_mb: list[list[ScheduleTask]],
        gradw_per_mb: list[list[ScheduleTask]] | None,
        mbs: int,
    ) -> None:
        """Append ``tasks_per_mb`` to ``out`` overlapping consecutive pairs.

        Pairs ``(0, 1), (2, 3), …``. Last microbatch is appended unpaired
        when ``mbs`` is odd. ``gradw_per_mb`` (if provided) is appended in
        microbatch order after each pair without overlap.
        """
        mb_idx = 0
        while mb_idx < mbs:
            if mb_idx + 1 < mbs:
                out.extend(
                    overlap_same_direction_tasks(
                        tasks_per_mb[mb_idx], tasks_per_mb[mb_idx + 1]
                    )
                )
                if gradw_per_mb is not None:
                    if gradw_per_mb[mb_idx]:
                        out.extend(gradw_per_mb[mb_idx])
                    if gradw_per_mb[mb_idx + 1]:
                        out.extend(gradw_per_mb[mb_idx + 1])
                mb_idx += 2
            else:
                out.extend(tasks_per_mb[mb_idx])
                if gradw_per_mb is not None and gradw_per_mb[mb_idx]:
                    out.extend(gradw_per_mb[mb_idx])
                mb_idx += 1
