"""Schedule-time tensor lifetime tracking and DROP_TENSOR event insertion.

After the ordering strategy has produced a per-rank task sequence, this module
post-processes it to insert explicit ``StageType.DROP_TENSOR`` tasks at the
earliest point where every consumer of a tensor has already been scheduled.

Usage::

    built_schedule = ordering_strategy.order(...)
    # (optional: validate before inserting DROP_TENSOR tasks)
    built_schedule = insert_free_events(
        built_schedule, meta_objects_info, free_delay=0
    )
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import TYPE_CHECKING, Any

from ydt_core.experimental.distributed.pipeline_parallel.common import (
    SEND_STAGES,
    SourceType,
    StageType,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.meta import TensorMeta
from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders.task_types import (
    DropTensorTask,
    ModelStageTask,
    P2PTask,
    ScheduleTask,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ydt_core.experimental.distributed.pipeline_parallel.meta_run.meta import (
        StageMeta,
    )

    # Type alias for the raw stages dict held by ScheduleBuilder /
    # PPMetaObjectsInfo. Keyed by ``(stage_id, StageType)`` where
    # ``stage_id`` is unique per forward call site; the StageMeta carries
    # ``module_id`` for module-instance lookups.
    PPStagesMetaDict = dict[tuple[str, StageType], StageMeta]
else:
    PPStagesMetaDict = Any


# Source types whose tensors may be freed by FREE events.
# PARAM and GRAD are excluded: params are persistent/managed by FSDP; grads are managed by the optimizer.
FREEABLE_SOURCES: frozenset[SourceType] = frozenset(
    {
        SourceType.FWD_OUTPUT,
        SourceType.BWD_OUTPUT,
        SourceType.ACTIVATION,
        SourceType.GRAD_W_ACTIVATION,
    }
)

# Stage types whose consumed tensors are looked up via pp_stages_meta.
_STAGES_WITH_META_INPUTS: frozenset[StageType] = frozenset(
    {
        StageType.FORWARD,
        StageType.FORWARD_NO_GRAD,
        StageType.BACKWARD,
        StageType.GRAD_W,
    }
)

# Stage types whose consumed tensors are carried directly in the task dict.
_STAGES_WITH_DICT_INPUTS: frozenset[StageType] = frozenset(
    {StageType.SEND, StageType.YCCL_SEND}
)


class TensorsState:
    """Tracks tensor consumption during schedule construction; emits FREE events.

    For every ``(tensor_id, mb_idx)`` pair, counts how many consumer stages
    have been scheduled so far.  Once that count reaches the total number of
    consumers recorded in ``TensorMeta.consumer_stages``, the tensor is
    transferred to a *freeable pool* with a countdown of ``free_delay`` steps.
    When the countdown reaches zero the tensor is ready for a FREE task.

    The state object is *stateful*: call :meth:`reset` before reusing it for a
    new schedule-generation pass (e.g. across ranks).

    Args:
        pp_stages_meta: The ``OrderedDict[(stage_id, StageType), StageMeta]``
            held by ``ScheduleBuilder.pp_stages_meta`` (or equivalently
            ``PPMetaObjectsInfo.pp_stages_meta``).
        free_delay: Number of additional tasks to wait after a tensor becomes
            freeable before emitting the FREE task.  ``0`` means "emit
            immediately after the last consumer task".
    """

    def __init__(
        self,
        pp_stages_meta: PPStagesMetaDict,
        *,
        free_delay: Mapping[StageType | str, int] | int = 0,
        stage_to_checkpoint_region: dict[str, int] | None = None,
        region_last_stages: set[str] | None = None,
    ) -> None:
        if isinstance(free_delay, int) and free_delay < 0:
            raise ValueError(f"free_delay must be >= 0, got {free_delay}")
        self._free_delay = free_delay
        self._stages = pp_stages_meta
        # Mapping from ``stage_id`` to its activation-checkpointing region
        # key. Stages absent from this map are not part of any region.
        # Checkpoint regions are per-call-site (stage_id) because a module
        # reused at different sites may be checkpointed in one site and not
        # another.
        self._stage_to_region: dict[str, int] = (
            dict(stage_to_checkpoint_region)
            if stage_to_checkpoint_region is not None
            else {}
        )
        # ``stage_id``s that are the *last* stage of their checkpoint region
        # (in forward order). Used to emit a DROP_TENSOR for the recomputed
        # region output after its BACKWARD runs -- there's no subsequent
        # scheduler consumer to trigger the drop via the default counting
        # path (BWD reads the recomputed FWD_OUTPUT through the autograd
        # graph rather than through ``input_dict``).
        self._region_last_stages: set[str] = (
            set(region_last_stages) if region_last_stages is not None else set()
        )
        # Flat tensor_id → TensorMeta index built once from all stage inputs/outputs.
        self._tensor_index: dict[int, TensorMeta] = self._build_tensor_index(
            pp_stages_meta
        )
        # (tensor_id, mb_idx) -> number of consumer stage schedulings recorded
        self._consumed_count: defaultdict[tuple[int, int], int] = defaultdict(int)
        # (tensor_id, mb_idx) -> remaining delay steps before FREE emission
        self._freeable_pool: dict[tuple[int, int], int] = {}
        # already emitted — guards against double-free in pathological schedules
        self._freed: set[tuple[int, int]] = set()

    @staticmethod
    def _build_tensor_index(pp_stages_meta: PPStagesMetaDict) -> dict[int, TensorMeta]:
        """Scan all stage inputs/outputs to build a flat tensor_id → TensorMeta map."""
        index: dict[int, TensorMeta] = {}
        for stage_meta in pp_stages_meta.values():
            for meta_dict in (
                stage_meta.inputs_meta_dict,
                stage_meta.outputs_meta_dict,
            ):
                for tensor_metas in meta_dict.values():
                    for tm in tensor_metas:
                        if isinstance(tm, TensorMeta) and tm.id not in index:
                            index[tm.id] = tm
        return index

    def reset(self) -> None:
        """Clear all counters (call once per rank before processing its schedule)."""
        self._consumed_count.clear()
        self._freeable_pool.clear()
        self._freed.clear()

    # ------------------------------------------------------------------
    # Tensor-id helpers
    # ------------------------------------------------------------------

    def _total_consumers(self, tensor_id: int) -> int:
        """Number of consumer stages recorded for this tensor in the meta-run."""
        tm = self._tensor_index.get(tensor_id)
        return len(tm.consumer_stages) if tm is not None else 0

    # ------------------------------------------------------------------
    # Per-task interface
    # ------------------------------------------------------------------

    def get_consumed_tensor_ids(
        self, task: ScheduleTask | dict[str, Any]
    ) -> list[tuple[int, int]]:
        """Return ``(tensor_id, mb_idx)`` pairs consumed by *task*.

        Only tensors with a source in :data:`FREEABLE_SOURCES` are returned.
        Scalars (loss tensors, i.e. consumer_stages is empty) are excluded
        automatically because :meth:`is_freeable` rejects them.

        Consumes are extracted differently depending on stage type:

        * For FORWARD / BACKWARD / GRAD_W / FORWARD_NO_GRAD stages the inputs
          are fetched from ``pp_stages_meta``.
        * For SEND stages the inputs are taken directly from
          ``task["inputs_tensor_dict"]`` (already populated by
          :meth:`StagePartitioner.generate_forward_tasks`).
        * All other stage types (RECV, UNSHARD, RESHARD, REDUCE, FREE) do not
          consume freeable tensors locally and return an empty list.
        """
        stage_type: StageType = task["type"]
        result: list[tuple[int, int]] = []

        if stage_type in _STAGES_WITH_META_INPUTS:
            # FORWARD_NO_GRAD reuses the FORWARD stage meta.
            stage_id: str = task["stage_id"]
            mb_idx: int = task["micro_batch_idx"]
            meta_stage_type = (
                StageType.FORWARD
                if stage_type == StageType.FORWARD_NO_GRAD
                else stage_type
            )
            stage_meta = self._stages.get((stage_id, meta_stage_type))
            if stage_meta is None:
                return result
            for source, tensor_metas in stage_meta.inputs_meta_dict.items():
                if source not in FREEABLE_SOURCES:
                    continue
                result.extend(
                    (tm.id, mb_idx) for tm in tensor_metas if isinstance(tm, TensorMeta)
                )

        elif stage_type in _STAGES_WITH_DICT_INPUTS:
            # For P2PTask (SEND), use send_tensors directly
            if isinstance(task, P2PTask):
                result.extend(task.send_tensors)
            else:
                mb_idx = task["micro_batch_idx"]
                inputs_dict = task.get("inputs_tensor_dict", {})
                for source, tensor_metas in inputs_dict.items():
                    if source not in FREEABLE_SOURCES:
                        continue
                    result.extend(
                        (tm.id, mb_idx)
                        for tm in tensor_metas
                        if isinstance(tm, TensorMeta)
                    )

        return result

    # ------------------------------------------------------------------
    # Activation-checkpointing helpers
    # ------------------------------------------------------------------

    def get_region_key(self, stage_id: str) -> int | None:
        """Return the checkpoint-region key for *stage_id*, or None."""
        return self._stage_to_region.get(stage_id)

    def is_region_last_stage(self, stage_id: str) -> bool:
        return stage_id in self._region_last_stages

    def get_stage_fwd_output_ids(
        self, stage_id: str, mb_idx: int
    ) -> list[tuple[int, int]]:
        """Return ``(tensor_id, mb_idx)`` pairs for the FORWARD outputs of a stage that are not yet in the freed/queued tracking.

        Used to drop the *recomputed* region-output FWD_OUTPUT after the
        matching BACKWARD has consumed it via the autograd graph: that
        tensor has no subsequent scheduler consumer to trigger the default
        DROP_TENSOR path.
        """
        ids: list[tuple[int, int]] = []
        stage_meta = self._stages.get((stage_id, StageType.FORWARD))
        if stage_meta is None:
            return ids
        for tm in stage_meta.outputs_meta_dict.get(SourceType.FWD_OUTPUT, []):
            if not isinstance(tm, TensorMeta):
                continue
            key = (tm.id, mb_idx)
            if key in self._freed or key in self._freeable_pool:
                continue
            ids.append(key)
        return ids

    def is_in_region_producer(self, tensor_id: int) -> bool:
        """True iff the tensor was produced inside a checkpoint region.

        Such a tensor will be re-allocated by the matching recomputation
        FORWARD; the scheduler must therefore allow itself to track and drop
        the recomputed copy a second time.
        """
        tm = self._tensor_index.get(tensor_id)
        if tm is None or tm.producer_stage is None:
            return False
        # ``producer_stage`` is ``(stage_id, StageType)``; region map is
        # keyed by stage_id.
        producer_stage_id = tm.producer_stage[0]
        return producer_stage_id in self._stage_to_region

    def untrack(self, key: tuple[int, int]) -> None:
        """Allow a previously-dropped tensor to be tracked and dropped again.

        Used for tensors produced inside a checkpoint region: after the
        scheduler emits a DROP_TENSOR for the original copy, this clears the
        tracking so the same ``(tensor_id, mb_idx)`` can pass through
        ``mark_consumed`` -> ``try_enqueue`` -> ``advance`` -> emission a
        second time when the recomputation FORWARD's matching consumer
        runs.
        """
        self._freed.discard(key)
        self._consumed_count.pop(key, None)
        self._freeable_pool.pop(key, None)

    def get_drop_grads_intermediate_input_ids(
        self, task: ModelStageTask
    ) -> list[tuple[int, int]]:
        """Return ``(tensor_id, mb_idx)`` pairs for *intermediate* FWD_OUTPUT inputs that may be safely freed after this drop_grads task consumed them.

        An input is *intermediate* iff its producer stage belongs to the
        same checkpoint region as ``task``. Such tensors are regenerated by
        the recomputation chain (the matching recompute FORWARD will produce
        them again from the region input), so dropping them now is safe.
        Inputs whose producer lies *outside* the region -- region inputs and
        skip-connection / residual-stream inputs -- are intentionally
        omitted: recompute does not regenerate them, so they must survive
        until the recomputation FORWARDs read them. Skipping ``mark_consumed``
        for them keeps their consumer count below total, so the default
        counting path will only drop them after the recompute task counts as
        the real consumer.
        """
        result: list[tuple[int, int]] = []
        region_key = self.get_region_key(task.stage_id)
        if region_key is None:
            return result
        mb_idx = task.micro_batch_idx
        stage_meta = self._stages.get((task.stage_id, StageType.FORWARD))
        if stage_meta is None:
            return result
        for tm in stage_meta.inputs_meta_dict.get(SourceType.FWD_OUTPUT, []):
            if not isinstance(tm, TensorMeta):
                continue
            producer = tm.producer_stage
            if producer is None:
                continue
            # producer is ``(stage_id, StageType)``; region map is per stage_id.
            producer_region = self._stage_to_region.get(producer[0])
            if producer_region == region_key:
                result.append((tm.id, mb_idx))
        return result

    def get_drop_grads_activation_ids(
        self, task: ModelStageTask
    ) -> list[tuple[int, int]]:
        """Return ids of saved activations to drop for a ``drop_grads=True`` FORWARD.

        These are the ``SourceType.ACTIVATION`` outputs registered for the
        FORWARD stage in the meta. The original copy stored during this
        drop_grads forward is useless -- recompute will regenerate it right
        before the matching backward.

        FWD_OUTPUT tensors are intentionally **not** in this list. Their
        lifetimes are managed by the default consumer-count logic: the drop
        is emitted by ``insert_free_events`` only when every meta-recorded
        consumer has run (which, for drop_grads inputs, ends up being the
        recompute FORWARD). This guarantees that both region inputs and
        intermediate region outputs stay alive long enough for recompute to
        read / regenerate them.

        Importantly, the returned ids are *not* added to ``_freed`` here:
        the same tensor_id will be re-allocated by the recomputation FORWARD,
        and the scheduler must still track its second lifecycle so it emits
        another DROP_TENSOR after BACKWARD consumes the recomputed copy.
        """
        ids: list[tuple[int, int]] = []
        mb_idx = task.micro_batch_idx
        stage_meta = self._stages.get((task.stage_id, StageType.FORWARD))
        if stage_meta is None:
            return ids
        for tm in stage_meta.outputs_meta_dict.get(SourceType.ACTIVATION, []):
            if isinstance(tm, TensorMeta):
                key = (tm.id, mb_idx)
                if key in self._freed or key in self._freeable_pool:
                    continue
                ids.append(key)
        return ids

    def is_cross_stream(self, tensor_id: int, mb_idx: int) -> bool:
        """True when the tensor is produced by a different stream than the consumer."""
        producer_stage = self._tensor_index[tensor_id].producer_stage
        consumer_stages = self._tensor_index[tensor_id].consumer_stages
        resources = []
        if producer_stage is not None:
            resources.append(self._stages[producer_stage].physical_resource)
        else:
            resources.append("GPU")
        resources.extend(
            [
                self._stages[consumer_stage].physical_resource
                for consumer_stage in consumer_stages
            ]
        )
        is_cross_stream = len(set(resources)) > 1
        return is_cross_stream

    def mark_consumed(self, tensor_id: int, mb_idx: int) -> None:
        """Record that one more consumer stage has been scheduled for this tensor."""
        key = (tensor_id, mb_idx)
        if key in self._freed or key in self._freeable_pool:
            return
        self._consumed_count[key] += 1

    def is_freeable(self, tensor_id: int, mb_idx: int) -> bool:
        """True when all consumer stages are scheduled and tensor is not yet queued."""
        key = (tensor_id, mb_idx)
        if key in self._freed or key in self._freeable_pool:
            return False
        total = self._total_consumers(tensor_id)
        if total == 0:
            # Scalar (e.g. loss) — never schedule a FREE event.
            return False
        return self._consumed_count.get(key, 0) >= total

    def try_enqueue(self, tensor_id: int, mb_idx: int, force: bool = False) -> None:
        """Move tensor to the freeable pool if :meth:`is_freeable` is True."""
        if self.is_freeable(tensor_id, mb_idx) or force:
            producer_stage = self._tensor_index[tensor_id].producer_stage
            if producer_stage is not None:
                producer_stage_type = producer_stage[1]
            else:
                producer_stage_type = StageType.FORWARD
            if isinstance(self._free_delay, int):
                delay = self._free_delay
            else:
                delay = self._free_delay.get(producer_stage_type, 0)
                if self.is_cross_stream(tensor_id, mb_idx):
                    delay = self._free_delay.get("cross_stream", delay)
            self._freeable_pool[(tensor_id, mb_idx)] = delay

    def flush_freeable_tensors(self) -> list[tuple[int, int]]:
        self._freed.update(self._freeable_pool.keys())
        ready = list(self._freeable_pool.keys())
        self._freeable_pool.clear()
        return ready

    def advance(self) -> list[tuple[int, int]]:
        """Decrement delay counters; return ``(tensor_id, mb_idx)`` ready to free.

        Call this once per task *after* calling :meth:`mark_consumed` and
        :meth:`try_enqueue` for that task.
        """
        ready: list[tuple[int, int]] = []
        still_waiting: dict[tuple[int, int], int] = {}
        for key, delay in self._freeable_pool.items():
            if delay <= 0:
                ready.append(key)
                self._freed.add(key)
            else:
                still_waiting[key] = delay - 1
        self._freeable_pool = still_waiting
        return ready


# ---------------------------------------------------------------------------
# Schedule post-processing
# ---------------------------------------------------------------------------


def insert_free_events(  # noqa
    schedule_by_rank: list[list[ScheduleTask]],
    pp_stages_meta: PPStagesMetaDict,
    *,
    free_delay: Mapping[StageType | str, int] | int = 0,
    stage_to_checkpoint_region: dict[str, int] | None = None,
    region_last_stages: set[str] | None = None,
) -> list[list[ScheduleTask]]:
    """Post-process an ordered per-rank schedule by inserting FREE tasks.

    Each rank's schedule is processed independently with a fresh
    :class:`TensorsState`.  After each task is appended to the output, its
    consumed tensors are marked, newly freeable tensors are enqueued with the
    configured delay, and any tensors whose countdown has reached zero produce
    a single FREE task inserted immediately after the triggering task.

    Activation checkpointing: a ``ModelStageTask`` with ``drop_grads=True``
    does **not** count its input consumption (so the FWD_OUTPUT tensors it
    just read -- region input *and* intermediate region outputs -- stay
    alive until the matching recompute FORWARD consumes them via the normal
    counting path). It emits an immediate ``DropTensorTask`` only for its
    saved activations, which will be regenerated by recompute.

    Args:
        schedule_by_rank: Ordered schedule per rank, as returned by the
            ordering strategy (list of plain-dict task lists).
        pp_stages_meta: The ``OrderedDict[(stage_id, StageType), StageMeta]``
            from ``ScheduleBuilder.pp_stages_meta``.
        free_delay: Extra tasks to wait after a tensor becomes freeable before
            emitting the FREE task (0 = emit as soon as possible).
        stage_to_checkpoint_region: Optional ``stage_id -> region_key`` map
            from :class:`StagePartitioner`. When provided, drives the
            checkpointing-aware drop logic above.

    Returns:
        A new schedule (same outer structure) with FREE tasks interspersed.
    """
    result: list[list[ScheduleTask]] = []
    for rank_schedule in schedule_by_rank:
        state = TensorsState(
            pp_stages_meta,
            free_delay=free_delay,
            stage_to_checkpoint_region=stage_to_checkpoint_region,
            region_last_stages=region_last_stages,
        )
        new_rank_schedule: list[ScheduleTask] = []
        remaining_local_consumers = Counter(
            tensor_pair
            for scheduled_task in rank_schedule
            for tensor_pair in state.get_consumed_tensor_ids(scheduled_task)
        )

        for task in rank_schedule:
            new_rank_schedule.append(task)
            consumed_tensor_ids = state.get_consumed_tensor_ids(task)
            for tensor_pair in consumed_tensor_ids:
                remaining_local_consumers[tensor_pair] -= 1

            if (
                isinstance(task, ModelStageTask)
                and task.type == StageType.FORWARD
                and task.drop_grads
            ):
                # Emit a DROP_TENSOR for the saved activations. We
                # deliberately do NOT add the activation ids to ``_freed``:
                # the recomputation FORWARD will re-allocate the *same*
                # tensor_id, and the matching BACKWARD must still go through
                # the default counting path so a second DROP_TENSOR is
                # emitted for the recomputed copy.
                drop_ids = state.get_drop_grads_activation_ids(task)
                if drop_ids:
                    new_rank_schedule.append(_make_drop_tensor_task(task, drop_ids))
                # Count only the FWD_OUTPUT inputs whose producer is *inside
                # the same region* (intermediate region tensors). Recompute
                # regenerates them, so it's safe to drop them immediately
                # after this task consumed them.
                #
                # Inputs whose producer is *outside* the region (region input
                # and skip-connection / residual-stream inputs that come from
                # earlier in the network) are intentionally not counted: they
                # must stay alive until the matching recompute FORWARD reads
                # them, and only the recompute counts as the real consumer
                # that triggers their DROP_TENSOR via the default path.
                for tensor_id, mb_idx in state.get_drop_grads_intermediate_input_ids(
                    task
                ):
                    state.mark_consumed(tensor_id, mb_idx)
                    state.try_enqueue(tensor_id, mb_idx)
            else:
                # Default counting path. Recompute FORWARD tasks count as
                # normal consumers here, which is exactly what triggers the
                # eventual DROP_TENSOR for the region input the original
                # drop_grads task deliberately did not count, and for the
                # recomputed ACTIVATION copies after BACKWARD.
                is_send = task["type"] in SEND_STAGES or task["type"] in (
                    StageType.SEND_RECV,
                    StageType.YCCL_SEND_RECV,
                )
                for tensor_id, mb_idx in consumed_tensor_ids:
                    if not is_send:
                        state.mark_consumed(tensor_id, mb_idx)
                    is_last_local_use = (
                        remaining_local_consumers[(tensor_id, mb_idx)] == 0
                    )
                    state.try_enqueue(
                        tensor_id,
                        mb_idx,
                        force=is_last_local_use,
                    )

            # Advance delay counters; collect tensors ready to emit.
            ready_pairs = state.advance()
            if ready_pairs:
                new_rank_schedule.append(_make_drop_tensor_task(task, ready_pairs))
                # Tensors produced inside a checkpoint region will be
                # re-allocated by the matching recomputation FORWARD. Clear
                # their tracking so the scheduler can mark_consumed → emit a
                # *second* DROP_TENSOR after the recomputed copy's consumer
                # runs (e.g. recompute FWD M_{i+1} for an internal
                # FWD_OUTPUT_M_i, or BACKWARD M_i for an ACTIVATION_M_i).
                for key in ready_pairs:
                    if state.is_in_region_producer(key[0]):
                        state.untrack(key)

            # After a BACKWARD on a region's *last* module, emit a final
            # DROP_TENSOR for the recomputed FWD_OUTPUT(s) of that module:
            # BWD reads them through the autograd graph (not via input_dict),
            # so the default counting path doesn't see this consumption and
            # would otherwise leave the recomputed region output alive in
            # the TensorInstance.
            if (
                isinstance(task, ModelStageTask)
                and task.type == StageType.BACKWARD
                and state.is_region_last_stage(task.stage_id)
            ):
                fwd_output_ids = state.get_stage_fwd_output_ids(
                    task.stage_id, task.micro_batch_idx
                )
                if fwd_output_ids:
                    new_rank_schedule.append(
                        _make_drop_tensor_task(task, fwd_output_ids)
                    )
                    for key in fwd_output_ids:
                        state._freed.add(key)
        # flush freeable tensors
        ready_pairs = state.flush_freeable_tensors()
        if ready_pairs:
            new_rank_schedule.append(_make_drop_tensor_task(task, ready_pairs))

        result.append(new_rank_schedule)
    return result


def _make_drop_tensor_task(
    triggering_task: ScheduleTask,
    tensor_pairs: list[tuple[int, int]],
) -> DropTensorTask:
    """Build a DROP_TENSOR task from a list of ``(tensor_id, mb_idx)`` pairs."""
    return DropTensorTask(
        type=StageType.DROP_TENSOR,
        tensors_to_drop=list(tensor_pairs),
    )
