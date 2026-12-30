from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

from ydt_core.experimental.distributed.pipeline_parallel.common import (
    RECV_STAGES,
    SEND_STAGES,
    SourceType,
    StageType,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.meta import (
    ModuleMeta,
    StageMeta,
    TensorMeta,
)

from .task_types import FSDPTask, P2PTask, ScheduleTask

if TYPE_CHECKING:
    from collections.abc import Sequence


class ScheduleValidator:
    """Validate cross-rank and per-rank schedule invariants."""

    def validate(
        self,
        pp_stages_meta: dict[tuple[str, StageType], StageMeta],
        schedule_by_rank: Sequence[Sequence[ScheduleTask]],
        fsdp_groups_by_rank: dict[int, dict[str, list[str]]] | None,
        *,
        n_chunks: int,
        n_microbatches: int,
    ) -> None:
        self._validate_rank_and_mbs(schedule_by_rank, n_chunks, n_microbatches)
        self._validate_send_recv_pairs(schedule_by_rank)
        self._validate_reduce_placement(schedule_by_rank, n_microbatches)
        self._validate_fsdp_groups(pp_stages_meta, fsdp_groups_by_rank)

    def _validate_fsdp_groups(
        self,
        pp_stages_meta: dict[tuple[str, StageType], StageMeta],
        fsdp_groups_by_rank: dict[int, dict[str, list[str]]] | None,
    ) -> None:
        if fsdp_groups_by_rank is None:
            return
        # ``fsdp_groups_by_rank`` is complementary module ownership/policy
        # information. Parameter-less modules do not need an FSDP group.
        all_module_ids: set[str] = set()
        for sm in pp_stages_meta.values():
            if sm.get_input_tensors_meta(SourceType.PARAM):
                all_module_ids.add(sm.module_id)
            leaves = (*sm.args_meta.iter_leaves(), *sm.kwargs_meta.iter_leaves())
            for leaf in leaves:
                if isinstance(leaf, ModuleMeta) and any(leaf.parameters_meta()):
                    all_module_ids.add(leaf.id)
                elif (
                    isinstance(leaf, TensorMeta)
                    and leaf.source == SourceType.PARAM
                    and leaf.owner_module_id is not None
                ):
                    all_module_ids.add(leaf.owner_module_id)
        all_fsdp_module_ids = {
            module_id
            for fsdp_groups in fsdp_groups_by_rank.values()
            for fsdp_group in fsdp_groups.values()
            for module_id in fsdp_group
        }
        assert all_module_ids <= all_fsdp_module_ids, (
            "FSDP complementary module metadata is missing parameter-bearing "
            f"stage modules: {all_module_ids - all_fsdp_module_ids}"
        )

    def _validate_rank_and_mbs(
        self,
        schedule_by_rank: Sequence[Sequence[ScheduleTask]],
        n_chunks: int,
        n_microbatches: int,
    ) -> None:
        if len(schedule_by_rank) != n_chunks:
            raise ValueError(
                f"Schedule rank count mismatch: expected {n_chunks}, got {len(schedule_by_rank)}."
            )
        for rank, tasks in enumerate(schedule_by_rank):
            for task in tasks:
                if isinstance(task, P2PTask) and task.local_rank != rank:
                    raise ValueError(
                        f"P2P task local_rank={task.local_rank} does not match "
                        f"containing rank plan {rank}"
                    )
                if "micro_batch_idx" in task:
                    mb = task["micro_batch_idx"]
                    if not (0 <= mb < n_microbatches):
                        raise ValueError(
                            f"Invalid micro_batch_idx={mb} at rank={rank}; expected [0, {n_microbatches})."
                        )
                if task["type"] in SEND_STAGES or task["type"] in RECV_STAGES:
                    peer_rank = task["peer_rank"]
                    if peer_rank is None or peer_rank == rank:
                        raise ValueError(
                            f"Invalid peer_rank={peer_rank} for {task['type'].name} at rank={rank}."
                        )
                    if not (0 <= peer_rank < n_chunks):
                        raise ValueError(
                            f"peer_rank out of range for {task['type'].name} at rank={rank}: {peer_rank}."
                        )

    def _validate_send_recv_pairs(
        self, schedule_by_rank: Sequence[Sequence[ScheduleTask]]
    ) -> None:
        send_counter: Counter[tuple[int, int, int]] = Counter()
        recv_counter: Counter[tuple[int, int, int]] = Counter()

        for rank, tasks in enumerate(schedule_by_rank):
            for task in tasks:
                stage_type = task["type"]
                if stage_type in SEND_STAGES:
                    key = (
                        task["micro_batch_idx"],
                        rank,
                        task["peer_rank"],
                    )
                    send_counter[key] += 1
                elif stage_type in RECV_STAGES:
                    key = (
                        task["micro_batch_idx"],
                        task["peer_rank"],
                        rank,
                    )
                    recv_counter[key] += 1

        missing_recv = send_counter - recv_counter
        missing_send = recv_counter - send_counter
        if missing_recv or missing_send:
            raise ValueError(
                "Schedule SEND/RECV mismatch detected. "
                f"missing_recv={dict(missing_recv)}, missing_send={dict(missing_send)}"
            )

    def _validate_reduce_placement(
        self, schedule_by_rank: Sequence[Sequence[ScheduleTask]], n_microbatches: int
    ) -> None:
        last_mb = n_microbatches - 1
        for rank, tasks in enumerate(schedule_by_rank):
            for task in tasks:
                if task["type"] != StageType.REDUCE:
                    continue
                # FSDPTask carries fsdp_group_id; derive micro_batch_idx
                # from context. REDUCE is always at last microbatch.
                if isinstance(task, FSDPTask):
                    # FSDPTask has no micro_batch_idx field; it is always
                    # generated at the last microbatch by the partitioner.
                    continue
                mb = task["micro_batch_idx"]
                if mb != last_mb:
                    raise ValueError(
                        f"REDUCE appears before final microbatch at rank={rank}, "
                        f"micro_batch_idx={mb}, expected={last_mb}."
                    )
