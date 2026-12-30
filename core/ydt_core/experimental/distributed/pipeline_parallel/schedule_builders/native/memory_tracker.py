"""Memory simulation for PP schedules.

Walks a built schedule rank-by-rank, tracking live tensor memory and
transient allocations to produce a per-rank memory timeline and peak.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from ydt_core.experimental.distributed.pipeline_parallel.common import (
    SourceType,
    StageType,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.meta import TensorMeta
from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders.task_types import (
    DropTensorTask,
    FSDPTask,
    ModelStageTask,
    P2PTask,
    ScheduleTask,
)

from .tensor_free_scheduler import PPStagesMetaDict, TensorsState

if TYPE_CHECKING:
    from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders.schedule_base import (
        Schedule,
    )

# ---------------------------------------------------------------------------
# dtype -> element size (avoids creating tensors at simulation time)
# ---------------------------------------------------------------------------

_DTYPE_TO_ELEMENT_SIZE: dict[torch.dtype, int] = {
    torch.float16: 2,
    torch.bfloat16: 2,
    torch.float32: 4,
    torch.float64: 8,
    torch.int8: 1,
    torch.int16: 2,
    torch.int32: 4,
    torch.int64: 8,
    torch.bool: 1,
    torch.uint8: 1,
}


def _tensor_bytes(tm: TensorMeta) -> int:
    """Compute the memory footprint of a TensorMeta in bytes."""
    elem_size = _DTYPE_TO_ELEMENT_SIZE.get(tm.dtype)
    if elem_size is None:
        elem_size = torch.tensor([], dtype=tm.dtype).element_size()
    return tm.numel * elem_size


# ---------------------------------------------------------------------------
# Output dataclasses
# ---------------------------------------------------------------------------


@dataclass
class MemorySnapshot:
    """Memory state after a single task executes."""

    task_index: int
    task_type: StageType
    task_label: str
    live_memory: int
    transient_peak: int
    cumulative_peak: int


@dataclass
class RankMemoryProfile:
    """Full memory profile for a single rank."""

    rank: int
    timeline: list[MemorySnapshot] = field(default_factory=list)
    peak_memory: int = 0


@dataclass
class MemoryReport:
    """Aggregated memory report for all ranks."""

    rank_profiles: list[RankMemoryProfile] = field(default_factory=list)
    global_peak: int = 0


# ---------------------------------------------------------------------------
# MemoryTracker
# ---------------------------------------------------------------------------


class MemoryTracker:
    """Simulate schedule memory usage from tensor metadata and task annotations.

    Args:
        pp_stages_meta: The ``OrderedDict[(stage_id, StageType), StageMeta]``
            used throughout the schedule builder pipeline.
    """

    def __init__(self, pp_stages_meta: PPStagesMetaDict) -> None:
        self._stages = pp_stages_meta
        self._tensor_index: dict[int, TensorMeta] = TensorsState._build_tensor_index(
            pp_stages_meta
        )

    def _tensor_size(self, tensor_id: int) -> int:
        tm = self._tensor_index.get(tensor_id)
        if tm is None:
            return 0
        return _tensor_bytes(tm)

    def _get_output_tensor_ids(self, stage_id: str, stage_type: StageType) -> list[int]:
        """Get output tensor IDs for a model stage."""
        meta_stage_type = (
            StageType.FORWARD if stage_type == StageType.FORWARD_NO_GRAD else stage_type
        )
        stage_meta = self._stages.get((stage_id, meta_stage_type))
        if stage_meta is None:
            return []
        result: list[int] = []
        for tensor_metas in stage_meta.outputs_meta_dict.values():
            result.extend(tm.id for tm in tensor_metas if isinstance(tm, TensorMeta))
        return result

    def _task_label(self, task: ScheduleTask) -> str:
        if isinstance(task, ModelStageTask):
            return f"{task.type.name}:{task.stage_id}:mb{task.micro_batch_idx}"
        if isinstance(task, FSDPTask):
            return f"{task.type.name}:group{task.fsdp_group_id}"
        if isinstance(task, P2PTask):
            return f"{task.type.name}:r{task.local_rank}->r{task.peer_rank}"
        if isinstance(task, DropTensorTask):
            n = len(task.tensors_to_drop)
            return f"DROP_TENSOR:{n}tensors"
        return task.type.name

    def track(self, schedule: Schedule) -> MemoryReport:
        """Run memory simulation across all ranks."""
        report = MemoryReport()
        for rank_idx, rank_plan in enumerate(schedule.rank_plans):
            profile = self._track_rank(rank_idx, rank_plan.steps)
            report.rank_profiles.append(profile)
            report.global_peak = max(report.global_peak, profile.peak_memory)
        return report

    def _get_storage_id(self, tensor_id: int) -> int | None:
        tm = self._tensor_index.get(tensor_id)
        return tm.storage_id if tm is not None else None

    def _get_source(self, tensor_id: int) -> SourceType | None:
        tm = self._tensor_index.get(tensor_id)
        return tm.source if tm is not None else None

    def _is_param_or_grad(self, tensor_id: int) -> bool:
        return self._get_source(tensor_id) in (SourceType.PARAM, SourceType.GRAD)

    def _add_tensor(  # noqa: D417
        self,
        tid: int,
        mb_idx: int | None,
        live_tensors: dict[tuple[int, int | None], int],
        live_storages: set[tuple[int, int | None]],
        *,
        force: bool = False,
    ) -> int:
        """Add a tensor if its storage is not already live.

        Args:
            force: If True, add regardless of storage (for FSDP UNSHARD).

        Returns bytes added (0 if skipped).
        """
        key = (tid, mb_idx)
        if key in live_tensors:
            return 0
        storage_id = self._get_storage_id(tid)
        if storage_id is not None:
            if self._is_param_or_grad(tid):
                storage_key: tuple[int, int | None] = (storage_id, 0)
            else:
                storage_key = (storage_id, mb_idx)
            if not force and storage_key in live_storages:
                return 0  # view of already-allocated storage
            live_storages.add(storage_key)
        size = self._tensor_size(tid)
        live_tensors[key] = size
        return size

    def _remove_tensor(
        self,
        tid: int,
        mb_idx: int | None,
        live_tensors: dict[tuple[int, int | None], int],
        live_storages: set[tuple[int, int | None]],
    ) -> int:
        """Remove a tensor if tracked. Returns bytes freed (0 if not tracked)."""
        key = (tid, mb_idx)
        if key not in live_tensors:
            return 0
        size = live_tensors.pop(key)
        storage_id = self._get_storage_id(tid)
        if storage_id is not None:
            storage_key = (
                (storage_id, 0) if self._is_param_or_grad(tid) else (storage_id, mb_idx)
            )
            live_storages.discard(storage_key)
        return size

    def _track_rank(  # noqa: PLR0912
        self, rank: int, rank_schedule: list[ScheduleTask]
    ) -> RankMemoryProfile:
        unshard_tasks: dict[str, FSDPTask] = {}

        profile = RankMemoryProfile(rank=rank)
        live_memory = 0
        cumulative_peak = 0
        live_tensors: dict[tuple[int, int | None], int] = {}
        live_storages: set[tuple[int, int | None]] = set()

        for task_idx, task in enumerate(rank_schedule):
            transient_bytes = 0

            if isinstance(task, ModelStageTask):
                output_ids = self._get_output_tensor_ids(task.stage_id, task.type)
                for tid in output_ids:
                    live_memory += self._add_tensor(
                        tid,
                        task.micro_batch_idx,
                        live_tensors,
                        live_storages,
                    )
                transient_bytes = int(task.transient_bytes)

            elif isinstance(task, FSDPTask):
                if task.type == StageType.UNSHARD:
                    unshard_tasks[task.fsdp_group_id] = task
                    for tid, mb_idx in task.tensor_ids:
                        live_memory += self._add_tensor(
                            tid,
                            mb_idx,
                            live_tensors,
                            live_storages,
                            force=False,
                        )
                elif task.type == StageType.RESHARD:
                    for tid, mb_idx in task.tensor_ids:
                        live_memory -= self._remove_tensor(
                            tid,
                            mb_idx,
                            live_tensors,
                            live_storages,
                        )
                elif task.type == StageType.REDUCE:
                    # accounting for reshard after reduce
                    param_ids = unshard_tasks[task.fsdp_group_id].tensor_ids
                    for tid, mb_idx in param_ids:
                        live_memory -= self._remove_tensor(
                            tid,
                            mb_idx,
                            live_tensors,
                            live_storages,
                        )

            elif isinstance(task, P2PTask):
                if task.type in (StageType.RECV, StageType.SEND_RECV):
                    for tid, mb_idx in task.recv_tensors:
                        live_memory += self._add_tensor(
                            tid,
                            mb_idx,
                            live_tensors,
                            live_storages,
                        )

            elif isinstance(task, DropTensorTask):
                for tid, mb_idx in task.tensors_to_drop:
                    live_memory -= self._remove_tensor(
                        tid,
                        mb_idx,
                        live_tensors,
                        live_storages,
                    )

            transient_peak = live_memory + transient_bytes
            cumulative_peak = max(cumulative_peak, transient_peak)

            profile.timeline.append(
                MemorySnapshot(
                    task_index=task_idx,
                    task_type=task.type,
                    task_label=self._task_label(task),
                    live_memory=live_memory,
                    transient_peak=transient_peak,
                    cumulative_peak=cumulative_peak,
                )
            )

        profile.peak_memory = cumulative_peak
        return profile
