from __future__ import annotations

from typing import TYPE_CHECKING

from ydt_core.experimental.distributed.pipeline_parallel.common import (
    EP_COMM_TAGS,
    RECV_STAGES,
    RESIDUAL_ADD_TAG,
    SEND_STAGES,
    StageType,
)
from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders.task_types import (
    FSDPTask,
    ScheduleTask,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


def priority_sort(schedules: list[list[ScheduleTask]]) -> None:  # noqa: PLR0912
    world_size = len(schedules)
    send_priority_map = {}
    step_priority = {}
    # Forward pass
    for rank, schedule in enumerate(schedules):
        for step in schedule:
            if step["type"] in SEND_STAGES and step["peer_rank"] == rank + 1:
                priority = rank + step["micro_batch_idx"]
                step_priority[id(step)] = priority
                send_priority_map[
                    (step["micro_batch_idx"], rank, step["peer_rank"])
                ] = priority

    for rank, schedule in enumerate(schedules):
        for step in schedule:
            if step["type"] in SEND_STAGES and step["peer_rank"] == rank - 1:
                priority = 2 * world_size - rank - 1 + step["micro_batch_idx"]
                step_priority[id(step)] = priority
                send_priority_map[
                    (step["micro_batch_idx"], rank, step["peer_rank"])
                ] = priority

    # Backward pass
    for rank, schedule in enumerate(schedules):
        for step in schedule:
            if step["type"] in RECV_STAGES:
                key = (step["micro_batch_idx"], step["peer_rank"], rank)
                if key not in send_priority_map:
                    raise ValueError(f"Missing SEND counterpart for RECV key={key}")
                step_priority[id(step)] = send_priority_map[key]

    # Sanity check
    for schedule in schedules:
        for step in schedule:
            if step["type"] in SEND_STAGES or step["type"] in RECV_STAGES:
                assert id(step) in step_priority

    for schedule in schedules:
        for i in range(len(schedule) - 1):
            step = schedule[i]
            next_idx = i + 1
            next_step = schedule[next_idx]
            while (
                next_step["type"] == StageType.GRAD_W and next_idx < len(schedule) - 1
            ):
                next_idx += 1
                next_step = schedule[next_idx]
            if step["type"] in SEND_STAGES or step["type"] in RECV_STAGES:
                if next_step["type"] in SEND_STAGES or next_step["type"] in RECV_STAGES:
                    priority_step = step_priority[id(step)]
                    priority_next_step = step_priority[id(next_step)]
                    if priority_step > priority_next_step:
                        schedule[i] = next_step
                        schedule[next_idx] = step
                    elif priority_step == priority_next_step:
                        # Same pair: SEND must run before RECV. Swap only when (RECV, SEND).
                        if step["type"] in RECV_STAGES:
                            schedule[i] = next_step
                            schedule[next_idx] = step


def _dedupe_fsdp_across(
    tasks_a: list[ScheduleTask], tasks_b: list[ScheduleTask]
) -> tuple[list[ScheduleTask], list[ScheduleTask]]:
    """Drop FSDP tasks made redundant by running ``tasks_a`` then ``tasks_b`` back-to-back.

    * UNSHARD: keep the first occurrence (in ``tasks_a``); drop dupes from ``tasks_b``.
    * RESHARD / REDUCE: keep the last occurrence (in ``tasks_b``); drop dupes from
      ``tasks_a`` so the group stays unsharded across the pair until the end.
    """
    unshard_in_a = {
        t.fsdp_group_id
        for t in tasks_a
        if isinstance(t, FSDPTask) and t.type == StageType.UNSHARD
    }
    reshard_in_b = {
        t.fsdp_group_id
        for t in tasks_b
        if isinstance(t, FSDPTask) and t.type == StageType.RESHARD
    }
    reduce_in_b = {
        t.fsdp_group_id
        for t in tasks_b
        if isinstance(t, FSDPTask) and t.type == StageType.REDUCE
    }
    deduped_a = [
        t
        for t in tasks_a
        if not (
            isinstance(t, FSDPTask)
            and (
                (t.type == StageType.RESHARD and t.fsdp_group_id in reshard_in_b)
                or (t.type == StageType.REDUCE and t.fsdp_group_id in reduce_in_b)
            )
        )
    ]
    deduped_b = [
        t
        for t in tasks_b
        if not (
            isinstance(t, FSDPTask)
            and t.type == StageType.UNSHARD
            and t.fsdp_group_id in unshard_in_a
        )
    ]
    return deduped_a, deduped_b


def _insert_into_pair(
    pair: list[list[ScheduleTask]], region: list[ScheduleTask], compute_type: StageType
) -> None:
    if compute_type == StageType.FORWARD:
        assert len(pair) == 0
        pair.append(region)
    elif compute_type == StageType.BACKWARD:
        assert len(pair) <= 1
        if len(pair) == 0:
            pair.extend([[], region])
        else:
            pair.append(region)
    else:
        raise ValueError(f"Invalid compute type: {compute_type}")


def _is_pair_ready(pair: list[list[ScheduleTask]]) -> bool:
    return len(pair) == 2  # noqa: PLR2004


def group_task_by_layers(
    bwd_tasks: list[ScheduleTask],
) -> list[list[list[ScheduleTask]]]:
    current_pair: list[list[ScheduleTask]] = []
    current_region: list[ScheduleTask] = []
    pairs = []
    current_compute_type = StageType.FORWARD
    for task in bwd_tasks:
        if task.type in (StageType.FORWARD, StageType.BACKWARD):
            if current_compute_type != task.type:
                if (
                    len(current_region) >= 2  # noqa: PLR2004
                    and current_region[-2].type == StageType.UNSHARD
                ):
                    unshard_task = current_region.pop(-2)
                elif (
                    len(current_region) >= 1
                    and current_region[-1].type == StageType.UNSHARD
                ):
                    unshard_task = current_region.pop(-1)
                else:
                    unshard_task = None
                _insert_into_pair(current_pair, current_region, current_compute_type)
                current_region = []
                current_compute_type = task.type
                if unshard_task:
                    current_region.append(unshard_task)
            if _is_pair_ready(current_pair):
                pairs.append(current_pair)
                current_pair = []
        current_region.append(task)

    if current_region:
        _insert_into_pair(current_pair, current_region, current_compute_type)
    if current_pair:
        pairs.append(current_pair)

    assert sum(len(pair[0]) + len(pair[1]) for pair in pairs) == len(bwd_tasks)
    return pairs


def schedule_bwd_mb_overlap_ep_recompute(
    bwd_mb: list[ScheduleTask],
) -> list[ScheduleTask]:
    """Overlap ``tail_i`` (from first ``BACKWARD``) with ``recompute_{i+1}`` at EP boundaries.

    Preserves ``generate_backward_tasks`` order within each module: backward
    ``lead`` (P2P / ``UNSHARD`` / deferred ``REDUCE``) runs **before** that
    module's recompute ``FORWARD`` chain; the **next** module's ``lead`` runs
    before we interleave this module's ``tail`` with the next recompute.
    """
    pairs = group_task_by_layers(bwd_mb)
    if not pairs:
        return []
    out: list[ScheduleTask] = []
    current_pair = pairs[0]
    out.extend(current_pair[0])
    for pair in pairs[1:]:
        out.extend(_overlap_block_tasks(current_pair[1], pair[0]))
        current_pair = pair
    out.extend(current_pair[1])
    assert len(out) == len(bwd_mb)
    return out


def overlap_same_direction_tasks(
    tasks_a: list[ScheduleTask], tasks_b: list[ScheduleTask]
) -> list[ScheduleTask]:
    """Overlap two same-direction microbatch task lists (both fwd, or both bwd).

    1. Drop redundant FSDP UNSHARD/RESHARD/REDUCE so each group is unsharded
       once and resharded/reduced once across the pair.
    2. Interleave the lists at EP-comm boundaries: ``A`` up to its first EP
       comm (inclusive), then ``B`` up to its first EP comm, then recurse on
       the remainders. This exposes EP comms in one microbatch to compute in
       the other.

    For two consecutive microbatches the EP-comm structure is identical, so
    no per-block grouping is needed: ``_overlap_block_tasks`` recursion does
    the right thing directly.
    """
    if not tasks_a or not tasks_b:
        return tasks_a + tasks_b
    tasks_a, tasks_b = _dedupe_fsdp_across(tasks_a, tasks_b)
    return _overlap_block_tasks(tasks_a, tasks_b)


def _slice_with_ops(
    tasks: list[ScheduleTask], op_names: Sequence[str]
) -> tuple[list[ScheduleTask], list[ScheduleTask]]:
    task = tasks[0]
    task_idx = 0
    total_tasks = len(tasks)
    while task["op_name"] not in op_names and task_idx < total_tasks - 1:
        task_idx += 1
        task = tasks[task_idx]
    return tasks[: task_idx + 1], tasks[task_idx + 1 :]


def _overlap_block_tasks(
    bwd_tasks: list[ScheduleTask], fwd_tasks: list[ScheduleTask]
) -> list[ScheduleTask]:
    if not bwd_tasks or not fwd_tasks:
        return bwd_tasks + fwd_tasks
    overlapped_tasks = []
    slice_ops = EP_COMM_TAGS
    fwd_pre, fwd_post = _slice_with_ops(fwd_tasks, slice_ops)
    bwd_pre, bwd_post = _slice_with_ops(bwd_tasks, slice_ops)
    overlapped_tasks.extend(bwd_pre)
    overlapped_tasks.extend(fwd_pre)

    overlapped_tasks.extend(_overlap_block_tasks(bwd_post, fwd_post))

    assert len(fwd_tasks) + len(bwd_tasks) == len(overlapped_tasks)
    return overlapped_tasks


def _group_by_blocks(tasks: list[ScheduleTask]) -> list[list[ScheduleTask]]:
    """Group tasks by transformer blocks == by two consecutive residuals."""
    grouped_tasks = []
    current_group = []
    residual_count = 0
    for task in tasks:
        current_group.append(task)
        if task["op_name"] == RESIDUAL_ADD_TAG:
            if residual_count == 1:
                grouped_tasks.append(current_group)
                current_group = []
                residual_count = 0
            else:
                residual_count += 1
    if current_group:
        grouped_tasks[-1].extend(current_group)
    return grouped_tasks


def overlap_bwd_fwd_tasks(
    bwd_tasks: list[ScheduleTask], fwd_tasks: list[ScheduleTask]
) -> list[ScheduleTask]:
    fwd_tasks_grouped = _group_by_blocks(fwd_tasks)

    # Reverse the backward tasks to group them by blocks in reverse order to match the forward tasks
    bwd_tasks_grouped_reversed = _group_by_blocks(bwd_tasks[::-1])
    bwd_tasks_grouped = [group[::-1] for group in bwd_tasks_grouped_reversed[::-1]]

    assert len(bwd_tasks_grouped) == len(fwd_tasks_grouped)
    overlapped_tasks = []
    for bwd_block, fwd_block in zip(bwd_tasks_grouped, fwd_tasks_grouped, strict=False):
        overlapped_tasks.extend(_overlap_block_tasks(bwd_block, fwd_block))

    assert len(fwd_tasks) + len(bwd_tasks) == len(overlapped_tasks)
    return overlapped_tasks
