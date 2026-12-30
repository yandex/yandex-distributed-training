from __future__ import annotations

import collections
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from ydt_core.experimental.distributed.pipeline_parallel.common import (
    CHECKPOINTING_EXCEPTIONS_OP_NAMES,
    EMBEDDING_TAG,
    LAYER_NORM_TAG,
    LINEAR_TAG,
    MOE_EXPERT_TAG,
    RESIDUAL_ADD_TAG,
    RMS_NORM_TAG,
    FSDPGroupingStrategy,
    SourceType,
    StageType,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.meta import (
    ModuleMeta,
    StageMeta,
    TensorMeta,
)
from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders.task_types import (
    FSDPTask,
    ModelStageTask,
    P2PTask,
    ScheduleTask,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

# Op names that are exceptions only when located outside transformer blocks.
# Inside a transformer block, normalisation layers are part of the checkpointing
# region; outside (e.g. final norm) they are not checkpointed.
_NORM_LIKE_OP_NAMES: frozenset[str] = frozenset(
    {LINEAR_TAG, LAYER_NORM_TAG, RMS_NORM_TAG}
)

# Op names that are always exceptions (never checkpointed) regardless of
# their position relative to transformer blocks.
_ALWAYS_CHECKPOINT_EXCEPTIONS: frozenset[str] = frozenset({EMBEDDING_TAG})

ChunkPartitioningStrategy = Literal["contiguous_balanced", "cyclic_balanced"]


class FSDPGroup:
    """Parameter-defined FSDP group with stage-consumer completion state."""

    def __init__(
        self,
        parameter_ids: list[int],
        module_ids: list[str],
        reshard_after_forward: bool = True,
    ) -> None:
        if not parameter_ids:
            raise ValueError("FSDP groups must contain at least one parameter")
        self.parameter_ids = list(dict.fromkeys(parameter_ids))
        self.module_ids = list(dict.fromkeys(module_ids))
        self.forward_consumer_keys: list[tuple[str, StageType]] = []
        self.backward_consumer_keys: list[tuple[str, StageType]] = []
        self.forward_consumer_complete: dict[tuple[str, StageType], bool] = {}
        self.backward_consumer_complete: dict[tuple[str, StageType], bool] = {}
        self.unsharded = False
        self.reduced = False
        self.reshard_after_forward = reshard_after_forward

    def set_consumers(
        self,
        forward_consumers: list[tuple[str, StageType]],
        backward_consumers: list[tuple[str, StageType]],
    ) -> None:
        self.forward_consumer_keys = list(dict.fromkeys(forward_consumers))
        self.backward_consumer_keys = list(dict.fromkeys(backward_consumers))
        self.forward_consumer_complete = dict.fromkeys(
            self.forward_consumer_keys, False
        )
        self.backward_consumer_complete = dict.fromkeys(
            self.backward_consumer_keys, False
        )

    def set_unsharded(self) -> None:
        self.unsharded = True
        self.reduced = False

    def set_reduced(self) -> None:
        self.reduced = True
        self.backward_consumer_complete = dict.fromkeys(
            self.backward_consumer_keys, False
        )

    def set_resharded(self) -> None:
        self.unsharded = False
        self.forward_consumer_complete = dict.fromkeys(
            self.forward_consumer_keys, False
        )

    def needs_unshard(self) -> bool:
        return not self.unsharded

    def needs_reshard(self) -> bool:
        return (
            all(self.forward_consumer_complete.values())
            and self.unsharded
            and self.reshard_after_forward
        )

    def needs_reduce(self) -> bool:
        return all(self.backward_consumer_complete.values()) and not self.reduced

    def mark_fwd_complete(self, consumer_key: tuple[str, StageType]) -> None:
        if consumer_key in self.forward_consumer_complete:
            self.forward_consumer_complete[consumer_key] = True

    def mark_bwd_complete(self, consumer_key: tuple[str, StageType]) -> None:
        if consumer_key in self.backward_consumer_complete:
            self.backward_consumer_complete[consumer_key] = True

    def get_modules(self) -> list[str]:
        return self.module_ids

    def get_parameter_ids(self) -> list[int]:
        return self.parameter_ids


class CheckpointRegion:
    """Stateful activation-checkpointing region. Mirrors :class:`FSDPGroup` style.

    Regions are keyed at **stage_id** granularity (i.e. per forward call site)
    so a module reused at several call sites can participate in different
    regions, each independently recomputed.

    During the original forward pass each stage of the region runs with
    ``drop_grads=True`` -- its saved activations are dropped immediately.
    During the backward pass, before the first BACKWARD touches the region,
    every stage's forward is recomputed (with ``drop_grads=False``) so the
    autograd graph is materialised, then the region's backwards run.

    Non-grad stages (e.g. ``reduce_num_tokens_per_expert``) are *part* of
    the region -- recompute must replay the full forward chain in order --
    but they have no BACKWARD task and so are not tracked in the
    bwd-completion bookkeeping.

    The state machine resets per micro-batch: ``mark_recomputed`` flips
    ``recomputed=True`` and zeroes the bwd-completion map; once all
    backward-bearing stages have ``mark_bwd_complete``, ``needs_clear``
    returns True and the caller invokes ``clear_recomputed`` to start the
    next micro-batch fresh.
    """

    def __init__(
        self, stage_id_list: Iterable[str], bwd_stage_ids: Iterable[str] | None = None
    ) -> None:
        self.stage_id_list = list(stage_id_list)
        bwd_ids = (
            list(bwd_stage_ids)
            if bwd_stage_ids is not None
            else list(self.stage_id_list)
        )
        self.bwd_stage_ids = bwd_ids
        self.stage_id_to_bwd_complete = dict.fromkeys(bwd_ids, False)
        self.recomputed = False

    def needs_recompute(self) -> bool:
        return not self.recomputed

    def needs_clear(self) -> bool:
        return self.recomputed and all(self.stage_id_to_bwd_complete.values())

    def mark_recomputed(self) -> None:
        self.recomputed = True
        self.stage_id_to_bwd_complete = dict.fromkeys(self.bwd_stage_ids, False)

    def clear_recomputed(self) -> None:
        self.recomputed = False

    def mark_bwd_complete(self, stage_id: str) -> None:
        if stage_id in self.stage_id_to_bwd_complete:
            self.stage_id_to_bwd_complete[stage_id] = True

    def get_stages(self) -> list[str]:
        return self.stage_id_list


@dataclass(frozen=True)
class PartitionedPPPlan:
    # Ordered ``stage_id``s per rank: drive task-list generation (one
    # ``ModelStageTask`` per stage_id per micro-batch).
    rank_fwd_stages: dict[int, list[str]]
    rank_bwd_stages: dict[int, list[str]]
    rank_grad_w_stages: dict[int, list[str]]
    # Unique ``module_id``s per rank: drive runtime module instantiation.
    # Derived from the stage lists via ``StageMeta.module_id``.
    rank_fwd_modules: dict[int, list[str]]
    fsdp_groups_by_rank: dict[int, dict[str, list[str]]] | None
    n_microbatches: int
    n_chunks: int


class StagePartitioner:
    """Partitioning + task-materialization helper.

    All stage iteration walks ``stage_id``s (unique per forward call site).
    Module-instance-level concerns (FSDP grouping, runtime instantiation)
    resolve ``module_id`` from ``stage_meta.module_id`` on demand, so a
    module reused across multiple call sites still produces a single FSDP
    entry and a single runtime instance.
    """

    def __init__(
        self,
        pp_stages_meta: dict[tuple[str, StageType], StageMeta],
        modules_meta: dict[str, ModuleMeta],
        *,
        p2p_backend: Literal["nccl", "yccl"] = "nccl",
        group_by_residual: bool = False,
        fuse_embed_head: bool = False,
        residual_boundary_ops: set[str] | None = None,
        chunk_partitioning_strategy: ChunkPartitioningStrategy = "contiguous_balanced",
        fsdp_grouping_strategy: FSDPGroupingStrategy = "match_stage_groups",
        checkpoint_activations: bool = False,
        checkpointing_exceptions_op_names: list[str] | None = None,
        zero_stage: Literal["1", "3"] = "1",
    ) -> None:
        self.pp_stages_meta = pp_stages_meta
        self.modules_meta = modules_meta
        self.zero_stage = zero_stage
        if p2p_backend == "nccl":
            self.send_stage_type = StageType.SEND
            self.recv_stage_type = StageType.RECV
        elif p2p_backend == "yccl":
            self.send_stage_type = StageType.YCCL_SEND
            self.recv_stage_type = StageType.YCCL_RECV
        else:
            raise ValueError(f"Unknown p2p backend: {p2p_backend}")
        self.group_by_residual = group_by_residual
        self.fuse_embed_head = fuse_embed_head
        self.residual_boundary_ops = (
            residual_boundary_ops
            if residual_boundary_ops is not None
            else {RESIDUAL_ADD_TAG}
        )
        self.chunk_partitioning_strategy = chunk_partitioning_strategy
        self.fsdp_grouping_strategy = fsdp_grouping_strategy
        self.checkpoint_activations = checkpoint_activations
        # Default exceptions: lm_head, embedding, layer_norm, rms_norm.
        # The norm-like ones are exceptions only outside transformer blocks
        # (see ``_is_checkpoint_exception``); the always-exceptions set covers
        # lm_head and embedding regardless of position.
        self.checkpointing_exceptions_op_names = (
            list(checkpointing_exceptions_op_names)
            if checkpointing_exceptions_op_names is not None
            else list(CHECKPOINTING_EXCEPTIONS_OP_NAMES)
        )
        self._exceptions_set: frozenset[str] = frozenset(
            self.checkpointing_exceptions_op_names
        )
        # FSDP membership is parameter-keyed; modules are complementary runtime
        # ownership/policy metadata. Checkpoint state remains stage-keyed.
        self._fsdp_groups: dict[str, FSDPGroup] = {}
        self._parameter_id_to_fsdp_group_key: dict[int, str] = {}
        self._parameter_meta_by_id: dict[int, TensorMeta] = {
            param.id: param
            for module_meta in self.modules_meta.values()
            for param in module_meta.parameters_meta()
            if isinstance(param, TensorMeta)
        }
        self._checkpoint_regions: dict[int, CheckpointRegion] = {}
        self._stage_id_to_checkpoint_region_key: dict[str, int] = {}

    # ------------------------------------------------------------------
    # Stage / module identity helpers
    # ------------------------------------------------------------------

    def _module_id_of(self, stage_id: str) -> str:
        """Resolve the owning ``module_id`` for a stage from its FORWARD meta."""
        return self.pp_stages_meta[stage_id, StageType.FORWARD].module_id

    def _referenced_module_ids_of(self, stage_id: str) -> list[str]:
        """All ``module_id``s whose state is touched by this stage."""
        stage_meta = self.pp_stages_meta[stage_id, StageType.FORWARD]
        leaves = (
            *stage_meta.args_meta.iter_leaves(),
            *stage_meta.kwargs_meta.iter_leaves(),
        )
        ids: list[str] = [stage_meta.module_id]
        for leaf in leaves:
            if isinstance(leaf, ModuleMeta):
                ids.append(leaf.id)
            elif isinstance(leaf, TensorMeta) and leaf.source == SourceType.PARAM:
                if leaf.owner_module_id is not None:
                    ids.append(leaf.owner_module_id)
        return list(dict.fromkeys(ids))

    def _is_residual_boundary(self, stage: StageMeta) -> bool:
        if self.residual_boundary_ops is not None:
            return getattr(stage, "op_name", None) in self.residual_boundary_ops
        return stage.op_name == RESIDUAL_ADD_TAG

    def _ordered_unique_stage_ids(self) -> list[str]:
        """Ordered ``stage_id``s of every FORWARD entry in ``pp_stages_meta``.

        Each ``stage_id`` corresponds to a unique forward call site; reused
        modules contribute multiple entries here in execution order.
        """
        return [
            stage_id
            for stage_id, stage_type in self.pp_stages_meta
            if stage_type == StageType.FORWARD
        ]

    # ------------------------------------------------------------------
    # Chunk grouping (transformer blocks / residual boundaries)
    # ------------------------------------------------------------------

    def _group_chunks_by_residual(self) -> tuple[dict[int, list[str]], dict[str, int]]:
        grouped_stages: dict[int, list[str]] = {}
        stage_id_to_group_key: dict[str, int] = {}
        current_group: list[str] = []
        current_group_id = 0
        for stage_id in self._ordered_unique_stage_ids():
            current_group.append(stage_id)
            stage = self.pp_stages_meta[stage_id, StageType.FORWARD]
            if self._is_residual_boundary(stage):
                grouped_stages[current_group_id] = current_group
                for s_id in current_group:
                    stage_id_to_group_key[s_id] = current_group_id
                current_group = []
                current_group_id += 1
        if self.fuse_embed_head:
            grouped_stages[current_group_id - 1].extend(current_group)
            for s_id in current_group:
                stage_id_to_group_key[s_id] = current_group_id - 1
        else:
            grouped_stages[current_group_id] = current_group
            for s_id in current_group:
                stage_id_to_group_key[s_id] = current_group_id
        return grouped_stages, stage_id_to_group_key

    def _group_chunks_by_transformer_blocks(
        self,
    ) -> tuple[dict[int, list[str]], dict[str, int]]:
        grouped_stages: dict[int, list[str]] = {}
        stage_id_to_group_key: dict[str, int] = {}
        current_group: list[str] = []
        current_group_id = 0
        residual_count = 0
        for stage_id in self._ordered_unique_stage_ids():
            current_group.append(stage_id)
            stage = self.pp_stages_meta[stage_id, StageType.FORWARD]
            if self._is_residual_boundary(stage):
                if residual_count == 1:
                    grouped_stages[current_group_id] = current_group
                    for s_id in current_group:
                        stage_id_to_group_key[s_id] = current_group_id
                    current_group = []
                    current_group_id += 1
                    residual_count = 0
                else:
                    residual_count += 1
        if self.fuse_embed_head:
            grouped_stages[current_group_id - 1].extend(current_group)
            for s_id in current_group:
                stage_id_to_group_key[s_id] = current_group_id - 1
        else:
            grouped_stages[current_group_id] = current_group
            for s_id in current_group:
                stage_id_to_group_key[s_id] = current_group_id
        return grouped_stages, stage_id_to_group_key

    def _build_grouping(self) -> tuple[dict[int, list[str]], dict[str, int]]:
        if self.group_by_residual:
            return self._group_chunks_by_residual()
        return self._group_chunks_by_transformer_blocks()

    def _build_group_to_rank(
        self, grouped_stages: dict[int, list[str]], n_chunks: int
    ) -> dict[int, int]:
        if self.chunk_partitioning_strategy == "cyclic_balanced":
            return {
                group_id: (idx % n_chunks)
                for idx, group_id in enumerate(grouped_stages.keys())
            }

        total_stages = len(grouped_stages)
        chunk_size = total_stages // n_chunks
        chunk_sizes = [chunk_size] * n_chunks
        for i in range(total_stages % n_chunks):
            chunk_sizes[i] += 1
        chunk_map = []
        for chunk_index, size in enumerate(chunk_sizes):
            chunk_map.extend([chunk_index] * size)
        return {
            group_id: chunk_map[i] for i, group_id in enumerate(grouped_stages.keys())
        }

    def _build_rank_maps(
        self,
        grouped_stages: dict[int, list[str]],
        group_to_rank: dict[int, int],
    ) -> tuple[
        dict[int, list[str]],  # rank_fwd_stages (ordered stage_ids)
        dict[int, list[str]],  # rank_bwd_stages (ordered stage_ids)
        dict[int, list[str]],  # rank_grad_w_stages (ordered stage_ids)
        dict[int, list[str]],  # rank_fwd_modules (unique module_ids)
        dict[str, int],  # module_to_primary_rank
    ]:
        """Project chunk-grouping into per-rank stage and module lists.

        ``rank_fwd_stages`` / ``rank_bwd_stages`` / ``rank_grad_w_stages``
        retain execution order at stage_id granularity (one entry per call
        site) and drive task-list generation. ``rank_fwd_modules`` collects
        the unique module_ids on each rank (a reused module appears once)
        and drives runtime module instantiation.
        """
        stage_to_rank: dict[str, int] = {}
        module_to_ranks: dict[str, list[int]] = collections.defaultdict(list)
        module_to_primary_rank: dict[str, int] = {}
        for group_id, stage_ids in grouped_stages.items():
            rank = group_to_rank[group_id]
            for stage_id in stage_ids:
                stage_to_rank[stage_id] = rank
                for module_id in self._referenced_module_ids_of(stage_id):
                    if rank not in module_to_ranks[module_id]:
                        module_to_ranks[module_id].append(rank)
                    module_to_primary_rank.setdefault(module_id, rank)

        rank_fwd_stages: dict[int, list[str]] = collections.defaultdict(list)
        rank_bwd_stages: dict[int, list[str]] = collections.defaultdict(list)
        rank_grad_w_stages: dict[int, list[str]] = collections.defaultdict(list)
        rank_fwd_modules: dict[int, dict[str, bool]] = collections.defaultdict(dict)
        for stage_id, stage_type in self.pp_stages_meta:
            assigned_rank = stage_to_rank.get(stage_id)
            if assigned_rank is None:
                continue
            rank = assigned_rank
            if stage_type == StageType.FORWARD:
                rank_fwd_stages[rank].append(stage_id)
                for module_id in self._referenced_module_ids_of(stage_id):
                    rank_fwd_modules[rank][module_id] = True
            elif stage_type == StageType.BACKWARD:
                rank_bwd_stages[rank].append(stage_id)
            elif stage_type == StageType.GRAD_W:
                rank_grad_w_stages[rank].append(stage_id)
        return (
            dict(rank_fwd_stages),
            dict(rank_bwd_stages),
            dict(rank_grad_w_stages),
            {r: list(mods) for r, mods in rank_fwd_modules.items()},
            module_to_primary_rank,
        )

    # ------------------------------------------------------------------
    # FSDP grouping
    # ------------------------------------------------------------------

    def _ordered_unique_module_ids(self) -> list[str]:
        """Unique module_ids preserving execution order of their first FORWARD."""
        return list(
            dict.fromkeys(
                m
                for stage_id in self._ordered_unique_stage_ids()
                for m in self._referenced_module_ids_of(stage_id)
            )
        )

    def _stage_group_to_module_group(self, stage_ids: list[str]) -> list[str]:
        """Project a list of stage_ids onto the unique module_ids they touch."""
        return list(
            dict.fromkeys(
                m for s in stage_ids for m in self._referenced_module_ids_of(s)
            )
        )

    def _parameter_ids_of_modules(self, module_ids: list[str]) -> list[int]:
        return list(
            dict.fromkeys(
                param.id
                for module_id in module_ids
                if (module_meta := self.modules_meta.get(module_id)) is not None
                for param in module_meta.parameters_meta()
                if isinstance(param, TensorMeta)
            )
        )

    def _stage_parameter_ids_of(self, stage_id: str) -> list[int]:
        stage_meta = self.pp_stages_meta[stage_id, StageType.FORWARD]
        return list(
            dict.fromkeys(
                param.id
                for param in stage_meta.get_input_tensors_meta(SourceType.PARAM)
            )
        )

    def _filter_experts(self, module_ids: list[str]) -> tuple[list[str], list[str]]:
        """Split ``module_ids`` into (expert_modules, non_expert_modules).

        Looks at any FORWARD stage of the module to decide.
        """
        expert_group: list[str] = []
        non_expert_group: list[str] = []
        # Find one representative FORWARD stage per module to read op_name.
        module_to_op: dict[str, str] = {}
        for stage_id, stage_type in self.pp_stages_meta:
            if stage_type != StageType.FORWARD:
                continue
            mid = self._module_id_of(stage_id)
            module_to_op.setdefault(
                mid, self.pp_stages_meta[stage_id, stage_type].op_name
            )
        for module_id in module_ids:
            if module_to_op.get(module_id) == MOE_EXPERT_TAG:
                expert_group.append(module_id)
            else:
                non_expert_group.append(module_id)
        return expert_group, non_expert_group

    def _initialize_fsdp_groups(
        self,
        grouped_stages: dict[int, list[str]],
    ) -> None:
        """Lower the existing module grouping policies to parameter groups."""
        self._fsdp_groups = {}
        self._parameter_id_to_fsdp_group_key = {}

        if self.fsdp_grouping_strategy == "per_module":
            for idx, module_id in enumerate(self._ordered_unique_module_ids()):
                self._add_fsdp_group(str(idx), [module_id])
        elif self.fsdp_grouping_strategy in (
            "experts_shard",
            "experts_projwise_shard",
        ):
            self._initialize_expert_fsdp_groups(grouped_stages)
        else:
            for key, stage_group in grouped_stages.items():
                module_group = self._stage_group_to_module_group(stage_group)
                self._add_fsdp_group(str(key), module_group)

        self._validate_parameter_group_coverage()
        self._initialize_fsdp_group_consumers()

    def _add_fsdp_group(
        self,
        key: str,
        module_ids: list[str],
        parameter_ids: list[int] | None = None,
    ) -> bool:
        params = (
            self._parameter_ids_of_modules(module_ids)
            if parameter_ids is None
            else parameter_ids
        )
        if not params:
            return False
        duplicate_ids = set(params) & self._parameter_id_to_fsdp_group_key.keys()
        if duplicate_ids:
            previous = {
                param_id: self._parameter_id_to_fsdp_group_key[param_id]
                for param_id in duplicate_ids
            }
            raise ValueError(
                f"Parameters assigned to multiple FSDP groups: {previous}; "
                f"new group={key}"
            )
        self._fsdp_groups[key] = FSDPGroup(params, module_ids)
        for param_id in params:
            self._parameter_id_to_fsdp_group_key[param_id] = key
        return True

    def _initialize_expert_fsdp_groups(
        self, grouped_stages: dict[int, list[str]]
    ) -> None:
        projections = ("up_proj", "gate_proj", "down_proj")
        projwise = self.fsdp_grouping_strategy == "experts_projwise_shard"
        dense_group_idx = 0
        for stage_group in grouped_stages.values():
            module_group = self._stage_group_to_module_group(stage_group)
            expert_group, non_expert_group = self._filter_experts(module_group)
            if projwise:
                for module_id in expert_group:
                    params = list(self.modules_meta[module_id].parameters_meta())
                    if len(params) != len(projections):
                        raise ValueError(
                            "experts_projwise_shard requires MoEMLP modules "
                            "with exactly three parameters ordered as "
                            "up_proj, gate_proj, down_proj; "
                            f"module_id={module_id!r} has {len(params)}"
                        )
                    for projection, param in zip(projections, params, strict=True):
                        self._add_fsdp_group(
                            f"{module_id}.{projection}", [module_id], [param.id]
                        )
            elif expert_group:
                self._add_fsdp_group(str(dense_group_idx), expert_group)
                dense_group_idx += 1
            if self._add_fsdp_group(str(dense_group_idx), non_expert_group):
                dense_group_idx += 1
        if self._fsdp_groups:
            last_group_key = next(reversed(self._fsdp_groups))
            self._fsdp_groups[last_group_key].reshard_after_forward = False

    def _validate_parameter_group_coverage(self) -> None:
        missing = [
            param_id
            for param_id in self._parameter_meta_by_id
            if param_id not in self._parameter_id_to_fsdp_group_key
        ]
        if missing:
            raise ValueError(f"Parameters missing from FSDP groups: {missing}")
        for stage_id in self._ordered_unique_stage_ids():
            unmapped = [
                param_id
                for param_id in self._stage_parameter_ids_of(stage_id)
                if param_id not in self._parameter_id_to_fsdp_group_key
            ]
            if unmapped:
                raise ValueError(
                    f"Stage {stage_id!r} has PARAM inputs missing from FSDP "
                    f"groups: {unmapped}"
                )

    def _initialize_fsdp_group_consumers(self) -> None:
        forward_consumers: dict[str, list[tuple[str, StageType]]] = (
            collections.defaultdict(list)
        )
        backward_consumers: dict[str, list[tuple[str, StageType]]] = (
            collections.defaultdict(list)
        )
        for stage_id in self._ordered_unique_stage_ids():
            group_keys = self._fsdp_group_keys_of(stage_id)
            for group_key in group_keys:
                forward_consumers[group_key].append((stage_id, StageType.FORWARD))
                if (stage_id, StageType.GRAD_W) in self.pp_stages_meta:
                    backward_consumers[group_key].append((stage_id, StageType.GRAD_W))
                elif (stage_id, StageType.BACKWARD) in self.pp_stages_meta:
                    backward_consumers[group_key].append((stage_id, StageType.BACKWARD))
        for group_key, group in self._fsdp_groups.items():
            group.set_consumers(
                forward_consumers[group_key], backward_consumers[group_key]
            )

    # ------------------------------------------------------------------
    # Checkpoint regions
    # ------------------------------------------------------------------

    def _is_inside_transformer_block_map(self) -> dict[str, bool]:
        """Mark each ``stage_id`` as inside/outside a transformer block.

        A transformer block is delimited by two ``residual_add`` boundaries.
        Stages from the start of the model (or end of previous block) up to
        and including the second residual of a pair are *inside* the block.
        Stages after the last residual (the trailing tail: final norm,
        lm_head, loss) are *outside*.
        """
        ordered = self._ordered_unique_stage_ids()
        is_residual = []
        for stage_id in ordered:
            stage = self.pp_stages_meta[stage_id, StageType.FORWARD]
            is_residual.append(self._is_residual_boundary(stage))

        block_end_indices: list[int] = []
        residual_count = 0
        for i, flag in enumerate(is_residual):
            if flag:
                residual_count += 1
                if residual_count % 2 == 0:
                    block_end_indices.append(i)

        inside = dict.fromkeys(ordered, False)
        prev = -1
        for end in block_end_indices:
            for i in range(prev + 1, end + 1):
                inside[ordered[i]] = True
            prev = end
        return inside

    def _is_checkpoint_exception(self, stage_id: str, inside_block: bool) -> bool:
        op_name = getattr(
            self.pp_stages_meta[stage_id, StageType.FORWARD], "op_name", None
        )
        if op_name is None or op_name not in self._exceptions_set:
            return False
        if op_name in _ALWAYS_CHECKPOINT_EXCEPTIONS:
            return True
        if op_name in _NORM_LIKE_OP_NAMES:
            return not inside_block
        return True

    def _initialize_checkpoint_regions(
        self, grouped_stages: dict[int, list[str]]
    ) -> None:
        """Build one checkpoint region per transformer block.

        Regions are keyed at stage_id granularity so reused modules at
        different call sites stay independent.
        """
        self._checkpoint_regions = {}
        self._stage_id_to_checkpoint_region_key = {}
        if not self.checkpoint_activations:
            return
        inside_map = self._is_inside_transformer_block_map()
        idx = 0
        for stage_group in grouped_stages.values():
            current: list[str] = []

            def finalize() -> None:
                nonlocal idx, current
                if not current:
                    return
                bwd_ids = [s for s in current if self._requires_grad(s)]
                self._checkpoint_regions[idx] = CheckpointRegion(
                    current, bwd_stage_ids=bwd_ids
                )
                for s in current:
                    self._stage_id_to_checkpoint_region_key[s] = idx
                idx += 1
                current = []

            for stage_id in stage_group:
                inside = inside_map.get(stage_id, False)
                if not inside or self._is_checkpoint_exception(stage_id, inside):
                    finalize()
                    continue
                current.append(stage_id)
            finalize()

    def _partition_fsdp_groups_by_rank(
        self,
        group_to_rank: dict[int, int],
        module_to_primary_rank: dict[str, int],
    ) -> dict[int, dict[str, list[str]]]:
        fsdp_groups_by_rank: dict[int, dict[str, list[str]]] = collections.defaultdict(
            dict
        )
        if self.fsdp_grouping_strategy != "match_stage_groups":
            for fsdp_key, fsdp_group in self._fsdp_groups.items():
                modules = fsdp_group.get_modules()
                rank = module_to_primary_rank[modules[0]]
                fsdp_groups_by_rank[rank][fsdp_key] = modules
            return fsdp_groups_by_rank
        for key, fsdp_group in self._fsdp_groups.items():
            fsdp_groups_by_rank[group_to_rank[int(key)]][key] = fsdp_group.get_modules()
        return fsdp_groups_by_rank

    def build(
        self, *, n_microbatches: int, n_chunks: int, dp: bool
    ) -> PartitionedPPPlan:
        grouped_stages, _ = self._build_grouping()
        group_to_rank = self._build_group_to_rank(grouped_stages, n_chunks)
        (
            rank_fwd_stages,
            rank_bwd_stages,
            rank_grad_w_stages,
            rank_fwd_modules,
            module_to_primary_rank,
        ) = self._build_rank_maps(grouped_stages, group_to_rank)

        fsdp_groups_by_rank = None
        if dp:
            self._initialize_fsdp_groups(grouped_stages)
            fsdp_groups_by_rank = dict(
                self._partition_fsdp_groups_by_rank(
                    group_to_rank, module_to_primary_rank
                )
            )
        else:
            self._fsdp_groups = {}
            self._parameter_id_to_fsdp_group_key = {}

        self._initialize_checkpoint_regions(grouped_stages)

        assert len(rank_fwd_stages) == n_chunks, (
            f"No enough modules for partitioning strategy {self.chunk_partitioning_strategy}"
        )

        return PartitionedPPPlan(
            rank_fwd_stages=rank_fwd_stages,
            rank_bwd_stages=rank_bwd_stages,
            rank_grad_w_stages=rank_grad_w_stages,
            rank_fwd_modules=rank_fwd_modules,
            fsdp_groups_by_rank=fsdp_groups_by_rank,
            n_microbatches=n_microbatches,
            n_chunks=n_chunks,
        )

    # ------------------------------------------------------------------
    # Tensor / stats lookups (stage_id keyed)
    # ------------------------------------------------------------------

    def _get_forward_boundary_tensor_dict(
        self,
        rank_fwd_stages: dict[int, list[str]],
        boundary_rank: int,
    ) -> dict[SourceType, list[TensorMeta]]:
        stage_rank = {
            stage_id: rank
            for rank, stage_ids in rank_fwd_stages.items()
            for stage_id in stage_ids
        }
        crossing: dict[int, TensorMeta] = {}
        for stage_id in self._ordered_unique_stage_ids():
            producer_rank = stage_rank[stage_id]
            if producer_rank > boundary_rank:
                continue
            stage_meta = self.pp_stages_meta[stage_id, StageType.FORWARD]
            for tensor_meta in stage_meta.get_output_tensors_meta(
                SourceType.FWD_OUTPUT
            ):
                if any(
                    consumer_type == StageType.FORWARD
                    and stage_rank.get(consumer_stage_id, producer_rank) > boundary_rank
                    for consumer_stage_id, consumer_type in tensor_meta.consumer_stages
                ):
                    crossing.setdefault(tensor_meta.id, tensor_meta)
        return {SourceType.FWD_OUTPUT: list(crossing.values())}

    def _get_backward_boundary_tensor_dict(
        self,
        rank_bwd_stages: dict[int, list[str]],
        boundary_rank: int,
    ) -> dict[SourceType, list[TensorMeta]]:
        stage_rank = {
            stage_id: rank
            for rank, stage_ids in rank_bwd_stages.items()
            for stage_id in stage_ids
        }
        crossing: dict[int, TensorMeta] = {}
        for stage_id in reversed(self._ordered_unique_stage_ids()):
            producer_rank = stage_rank.get(stage_id)
            if producer_rank is None or producer_rank <= boundary_rank:
                continue
            stage_meta = self.pp_stages_meta[stage_id, StageType.BACKWARD]
            for tensor_meta in stage_meta.get_output_tensors_meta(
                SourceType.BWD_OUTPUT
            ):
                if any(
                    consumer_type == StageType.BACKWARD
                    and stage_rank.get(consumer_stage_id, producer_rank)
                    <= boundary_rank
                    for consumer_stage_id, consumer_type in tensor_meta.consumer_stages
                ):
                    crossing.setdefault(tensor_meta.id, tensor_meta)
        return {SourceType.BWD_OUTPUT: list(crossing.values())}

    # ------------------------------------------------------------------
    # FSDP-state helpers
    #
    # A stage can consume parameters from multiple FSDP groups. Predicate
    # helpers aggregate exact PARAM tensor edges; mutators operate on one
    # group key so emitters preserve deterministic collective order.
    # ------------------------------------------------------------------

    def _fsdp_group_keys_of(self, stage_id: str) -> list[str]:
        """Ordered FSDP groups containing the stage's PARAM inputs."""
        if not self._fsdp_groups:
            return []
        keys: dict[str, None] = {}
        for param_id in self._stage_parameter_ids_of(stage_id):
            key = self._parameter_id_to_fsdp_group_key.get(param_id)
            if key is not None:
                keys.setdefault(key, None)
        return list(keys)

    def _requires_grad(self, stage_id: str) -> bool:
        return self.pp_stages_meta[stage_id, StageType.FORWARD].stage_requires_grad

    def _set_group_unsharded(self, group_key: str) -> None:
        self._fsdp_groups[group_key].set_unsharded()

    def _set_group_resharded(self, group_key: str) -> None:
        self._fsdp_groups[group_key].set_resharded()

    def _set_group_reduced(self, group_key: str) -> None:
        self._fsdp_groups[group_key].set_reduced()

    def _mark_bwd_complete(self, stage_id: str, stage_type: StageType) -> None:
        if not self._fsdp_groups:
            return
        consumer_key = (stage_id, stage_type)
        for group_key in self._fsdp_group_keys_of(stage_id):
            self._fsdp_groups[group_key].mark_bwd_complete(consumer_key)

    def _mark_fwd_complete(self, stage_id: str) -> None:
        if not self._fsdp_groups:
            return
        consumer_key = (stage_id, StageType.FORWARD)
        for group_key in self._fsdp_group_keys_of(stage_id):
            self._fsdp_groups[group_key].mark_fwd_complete(consumer_key)

    # ------------------------------------------------------------------
    # Checkpoint-region helpers (stage_id keyed throughout)
    # ------------------------------------------------------------------

    def _stage_in_checkpoint_region(self, stage_id: str) -> bool:
        return stage_id in self._stage_id_to_checkpoint_region_key

    def _checkpoint_region_for(self, stage_id: str) -> CheckpointRegion | None:
        key = self._stage_id_to_checkpoint_region_key.get(stage_id)
        if key is None:
            return None
        return self._checkpoint_regions[key]

    def _mark_recomputed(self, stage_id: str) -> None:
        region = self._checkpoint_region_for(stage_id)
        if region is not None:
            region.mark_recomputed()

    def _mark_checkpoint_bwd_complete(self, stage_id: str) -> None:
        region = self._checkpoint_region_for(stage_id)
        if region is not None:
            region.mark_bwd_complete(stage_id)

    def _maybe_clear_recomputed(self, stage_id: str) -> None:
        region = self._checkpoint_region_for(stage_id)
        if region is not None and region.needs_clear():
            region.clear_recomputed()

    # ------------------------------------------------------------------
    # Stats / tensor-id helpers
    # ------------------------------------------------------------------

    # Default gpu time: 3.0 microseconds (3000 nanoseconds).
    _DEFAULT_GPU_TIME_US: float = 3000

    def _get_gpu_time_us(self, stage_id: str, stage_type: StageType) -> float:
        stage_meta = self.pp_stages_meta.get((stage_id, stage_type))
        if stage_meta is not None and stage_meta.stage_statistics is not None:
            return stage_meta.stage_statistics.gpu.mean
        return self._DEFAULT_GPU_TIME_US

    def _get_allocated_bytes(self, stage_id: str, stage_type: StageType) -> float:
        stage_meta = self.pp_stages_meta.get((stage_id, stage_type))
        if stage_meta is not None and stage_meta.stage_statistics is not None:
            return stage_meta.stage_statistics.allocated_bytes.mean
        return 0.0

    def _get_persistent_bytes(self, stage_id: str, stage_type: StageType) -> float:
        stage_meta = self.pp_stages_meta.get((stage_id, stage_type))
        if stage_meta is not None and stage_meta.stage_statistics is not None:
            return stage_meta.stage_statistics.persistent_bytes.mean
        return 0.0

    def _get_transient_bytes(self, stage_id: str, stage_type: StageType) -> float:
        stage_meta = self.pp_stages_meta.get((stage_id, stage_type))
        if stage_meta is not None and stage_meta.stage_statistics is not None:
            return stage_meta.stage_statistics.transient_bytes.mean
        return 0.0

    @staticmethod
    def _extract_tensor_ids(
        tensor_dict: dict[SourceType, list[TensorMeta]], mb_idx: int
    ) -> list[tuple[int, int]]:
        result: list[tuple[int, int]] = []
        for metas in tensor_dict.values():
            result.extend((tm.id, mb_idx) for tm in metas if isinstance(tm, TensorMeta))
        return result

    def _get_fsdp_group_param_ids(self, group_key: str) -> list[tuple[int, int | None]]:
        return [
            (param_id, 0)
            for param_id in self._fsdp_groups[group_key].get_parameter_ids()
        ]

    def _get_fsdp_group_grad_ids(self, group_key: str) -> list[tuple[int, int | None]]:
        """Collect ``(tensor_id, 0)`` for all grad tensors in the FSDP group."""
        result: list[tuple[int, int | None]] = []
        for param_id in self._fsdp_groups[group_key].get_parameter_ids():
            param = self._parameter_meta_by_id.get(param_id)
            if param is not None and param.grad is not None:
                result.append((param.grad.id, 0))
        return result

    # ------------------------------------------------------------------
    # Task generation
    # ------------------------------------------------------------------

    def generate_forward_tasks(
        self,
        *,
        rank_fwd_stages: dict[int, list[str]],
        n_microbatches: int,
        n_chunks: int,
    ) -> list[list[list[ScheduleTask]]]:
        fwd_tasks: list[list[list[ScheduleTask]]] = [
            [[] for _ in range(n_microbatches)] for _ in range(n_chunks)
        ]
        for rank in range(n_chunks):
            if not rank_fwd_stages.get(rank):
                continue
            for mb_idx in range(n_microbatches):
                # Reshard after forward for zero stage 3
                if self.zero_stage == "3":
                    for stage_id in rank_fwd_stages[rank]:
                        for group_key in self._fsdp_group_keys_of(stage_id):
                            self._set_group_resharded(group_key)
                if rank > 0:
                    recv_td = self._get_forward_boundary_tensor_dict(
                        rank_fwd_stages,
                        rank - 1,
                    )
                    fwd_tasks[rank][mb_idx].append(
                        P2PTask(
                            type=self.recv_stage_type,
                            send_tensors=[],
                            recv_tensors=self._extract_tensor_ids(recv_td, mb_idx),
                            local_rank=rank,
                            peer_rank=rank - 1,
                            gpu_time=self._DEFAULT_GPU_TIME_US,
                        )
                    )
                for stage_id in rank_fwd_stages[rank]:
                    self.maybe_append_unshard_inplace(stage_id, fwd_tasks[rank][mb_idx])
                    fwd_tasks[rank][mb_idx].append(
                        ModelStageTask(
                            type=StageType.FORWARD,
                            stage_id=stage_id,
                            micro_batch_idx=mb_idx,
                            op_name=self.pp_stages_meta[
                                stage_id, StageType.FORWARD
                            ].op_name,
                            gpu_time=self._get_gpu_time_us(stage_id, StageType.FORWARD),
                            allocated_bytes=self._get_allocated_bytes(
                                stage_id, StageType.FORWARD
                            ),
                            persistent_bytes=self._get_persistent_bytes(
                                stage_id, StageType.FORWARD
                            ),
                            transient_bytes=self._get_transient_bytes(
                                stage_id, StageType.FORWARD
                            ),
                            drop_grads=self._stage_in_checkpoint_region(stage_id),
                        )
                    )
                    self._mark_fwd_complete(stage_id)
                    self.maybe_append_reshard_inplace(stage_id, fwd_tasks[rank][mb_idx])
                if rank < n_chunks - 1:
                    send_td = self._get_forward_boundary_tensor_dict(
                        rank_fwd_stages,
                        rank,
                    )
                    fwd_tasks[rank][mb_idx].append(
                        P2PTask(
                            type=self.send_stage_type,
                            send_tensors=self._extract_tensor_ids(send_td, mb_idx),
                            recv_tensors=[],
                            local_rank=rank,
                            peer_rank=rank + 1,
                            gpu_time=self._DEFAULT_GPU_TIME_US,
                        )
                    )
        return fwd_tasks

    def generate_backward_tasks(
        self,
        *,
        rank_bwd_stages: dict[int, list[str]],
        rank_grad_w_stages: dict[int, list[str]],
        n_microbatches: int,
        n_chunks: int,
    ) -> tuple[list[list[list[ScheduleTask]]], list[list[list[ScheduleTask]]]]:
        bwd_tasks: list[list[list[ScheduleTask]]] = [
            [[] for _ in range(n_microbatches)] for _ in range(n_chunks)
        ]
        gradw_tasks: list[list[list[ScheduleTask]]] = [
            [[] for _ in range(n_microbatches)] for _ in range(n_chunks)
        ]
        for rank in range(n_chunks):
            if not rank_bwd_stages.get(rank):
                continue
            grad_w_stages = rank_grad_w_stages.get(rank, [])
            for mb_idx in range(n_microbatches):
                if rank < n_chunks - 1:
                    recv_td = self._get_backward_boundary_tensor_dict(
                        rank_bwd_stages,
                        rank,
                    )
                    bwd_tasks[rank][mb_idx].append(
                        P2PTask(
                            type=self.recv_stage_type,
                            send_tensors=[],
                            recv_tensors=self._extract_tensor_ids(recv_td, mb_idx),
                            local_rank=rank,
                            peer_rank=rank + 1,
                            gpu_time=self._DEFAULT_GPU_TIME_US,
                        )
                    )
                for stage_id in rank_bwd_stages[rank]:
                    self.maybe_append_unshard_inplace(stage_id, bwd_tasks[rank][mb_idx])
                    self.maybe_append_recompute_inplace(
                        stage_id, mb_idx, bwd_tasks[rank][mb_idx]
                    )
                    bwd_tasks[rank][mb_idx].append(
                        ModelStageTask(
                            type=StageType.BACKWARD,
                            stage_id=stage_id,
                            micro_batch_idx=mb_idx,
                            op_name=self.pp_stages_meta[
                                stage_id, StageType.BACKWARD
                            ].op_name,
                            gpu_time=self._get_gpu_time_us(
                                stage_id, StageType.BACKWARD
                            ),
                            allocated_bytes=self._get_allocated_bytes(
                                stage_id, StageType.BACKWARD
                            ),
                            persistent_bytes=self._get_persistent_bytes(
                                stage_id, StageType.BACKWARD
                            ),
                            transient_bytes=self._get_transient_bytes(
                                stage_id, StageType.BACKWARD
                            ),
                        )
                    )
                    self._mark_checkpoint_bwd_complete(stage_id)
                    self._maybe_clear_recomputed(stage_id)
                    if stage_id not in grad_w_stages:
                        if mb_idx == n_microbatches - 1 or self.zero_stage == "3":
                            self._mark_bwd_complete(stage_id, StageType.BACKWARD)
                        self.maybe_append_reduce_inplace(
                            stage_id, bwd_tasks[rank][mb_idx]
                        )
                if rank > 0:
                    send_td = self._get_backward_boundary_tensor_dict(
                        rank_bwd_stages,
                        rank - 1,
                    )
                    bwd_tasks[rank][mb_idx].append(
                        P2PTask(
                            type=self.send_stage_type,
                            send_tensors=self._extract_tensor_ids(send_td, mb_idx),
                            recv_tensors=[],
                            local_rank=rank,
                            peer_rank=rank - 1,
                            gpu_time=self._DEFAULT_GPU_TIME_US,
                        )
                    )
                for stage_id in grad_w_stages:
                    gradw_tasks[rank][mb_idx].append(
                        ModelStageTask(
                            type=StageType.GRAD_W,
                            stage_id=stage_id,
                            micro_batch_idx=mb_idx,
                            op_name="grad_w",
                            gpu_time=self._get_gpu_time_us(stage_id, StageType.GRAD_W),
                            allocated_bytes=self._get_allocated_bytes(
                                stage_id, StageType.GRAD_W
                            ),
                            persistent_bytes=self._get_persistent_bytes(
                                stage_id, StageType.GRAD_W
                            ),
                            transient_bytes=self._get_transient_bytes(
                                stage_id, StageType.GRAD_W
                            ),
                        )
                    )
                    if mb_idx == n_microbatches - 1 or self.zero_stage == "3":
                        self._mark_bwd_complete(stage_id, StageType.GRAD_W)
                    self.maybe_append_reduce_inplace(
                        stage_id, gradw_tasks[rank][mb_idx]
                    )
        return bwd_tasks, gradw_tasks

    def maybe_append_reduce_inplace(
        self, stage_id: str, task_list: list[ScheduleTask]
    ) -> None:
        for group_key in reversed(self._fsdp_group_keys_of(stage_id)):
            if not self._fsdp_groups[group_key].needs_reduce():
                continue
            task_list.append(
                FSDPTask(
                    type=StageType.REDUCE,
                    fsdp_group_id=group_key,
                    tensor_ids=self._get_fsdp_group_grad_ids(group_key),
                    gpu_time=self._DEFAULT_GPU_TIME_US,
                )
            )
            self._set_group_reduced(group_key)
            self._set_group_resharded(group_key)

    def maybe_append_reshard_inplace(
        self, stage_id: str, task_list: list[ScheduleTask]
    ) -> None:
        if self.zero_stage == "1":
            return
        for group_key in self._fsdp_group_keys_of(stage_id):
            if not self._fsdp_groups[group_key].needs_reshard():
                continue
            task_list.append(
                FSDPTask(
                    type=StageType.RESHARD,
                    fsdp_group_id=group_key,
                    tensor_ids=self._get_fsdp_group_param_ids(group_key),
                )
            )
            self._set_group_resharded(group_key)

    def maybe_append_recompute_inplace(
        self, stage_id: str, mb_idx: int, task_list: list[ScheduleTask]
    ) -> None:
        """Emit recomputation FORWARD tasks for the region of *stage_id*.

        Called once per region (gated by ``needs_recompute``) right before
        the first BACKWARD that touches the region. Recompute tasks have
        ``drop_grads=False`` -- the regenerated activations must persist
        until the backward consumes them.

        Each recompute FORWARD is preceded by ``maybe_append_unshard_inplace``
        so that any FSDP group that hasn't been unsharded yet (typically the
        ``experts_shard`` expert group, whose outer UNSHARD only fires at
        backward time on the expert module) is materialised before recompute
        reads its parameters.
        """
        region = self._checkpoint_region_for(stage_id)
        if region is None or not region.needs_recompute():
            return
        for s_id in region.get_stages():
            self.maybe_append_unshard_inplace(s_id, task_list)
            task_list.append(
                ModelStageTask(
                    type=StageType.FORWARD,
                    stage_id=s_id,
                    micro_batch_idx=mb_idx,
                    op_name=self.pp_stages_meta[s_id, StageType.FORWARD].op_name,
                    gpu_time=self._get_gpu_time_us(s_id, StageType.FORWARD),
                    allocated_bytes=self._get_allocated_bytes(s_id, StageType.FORWARD),
                    persistent_bytes=self._get_persistent_bytes(
                        s_id, StageType.FORWARD
                    ),
                    transient_bytes=self._get_transient_bytes(s_id, StageType.FORWARD),
                    drop_grads=False,
                )
            )
        self._mark_recomputed(stage_id)

    def maybe_append_unshard_inplace(
        self, stage_id: str, task_list: list[ScheduleTask]
    ) -> None:
        for group_key in self._fsdp_group_keys_of(stage_id):
            if not self._fsdp_groups[group_key].needs_unshard():
                continue
            if len(task_list) > 0 and task_list[-1]["type"] == StageType.REDUCE:
                reduce_task = task_list.pop()
            else:
                reduce_task = None
            task_list.append(
                FSDPTask(
                    type=StageType.UNSHARD,
                    fsdp_group_id=group_key,
                    tensor_ids=self._get_fsdp_group_param_ids(group_key),
                    gpu_time=self._DEFAULT_GPU_TIME_US,
                )
            )
            if reduce_task:
                task_list.append(reduce_task)
            self._set_group_unsharded(group_key)
