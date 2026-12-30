from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders.schedule_base import (
    FSDPGroupPlan,
    PPRankPlan,
    RankFSDPPlan,
    Schedule,
)
from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders.schedule_validator import (
    ScheduleValidator,
)
from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders.task_types import (
    OptimizerStepTask,
    ScheduleTask,
)

from .stage_partitioner import PartitionedPPPlan, StagePartitioner
from .strategies import ScheduleOrderingStrategy, build_ordering_strategy
from .tensor_free_scheduler import insert_free_events

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from ydt_core.experimental.distributed.pipeline_parallel.common import (
        ChunkPartitioningStrategy,
        FSDPGroupingStrategy,
        SourceType,
        StageType,
    )
    from ydt_core.experimental.distributed.pipeline_parallel.meta_run.meta import (
        MetaList,
        ModuleMeta,
        StageMeta,
    )

DEFAULT_FREE_DELAY: Mapping[StageType | str, int] = {
    "cross_stream": 4,
}


class ScheduleBuilder:
    def __init__(
        self,
        pp_stages_meta: dict[tuple[str, StageType], StageMeta],
        modules_meta: dict[str, ModuleMeta],
        group_by_residual: bool = True,
        fuse_embed_head: bool = False,
        checkpoint_activations: bool = False,
        use_grad_w: bool = False,
        p2p_backend: Literal["nccl", "yccl"] = "nccl",
        residual_boundary_ops: set[str] | None = None,
        chunk_partitioning_strategy: ChunkPartitioningStrategy = "contiguous_balanced",
        fsdp_grouping_strategy: FSDPGroupingStrategy = "experts_shard",
        ordering_strategy: str | ScheduleOrderingStrategy = "sequential",
        enable_free_events: bool = True,
        free_delay: Mapping[StageType | str, int] | int = DEFAULT_FREE_DELAY,
        overlap_ep: bool = False,
        overlap_ep_recompute: bool = False,
        checkpointing_exceptions_op_names: list[str] | None = None,
        zero_stage: Literal["1", "3"] = "1",
        include_optimizer: bool = True,
    ) -> None:
        self.pp_stages_meta = pp_stages_meta
        self.modules_meta = modules_meta
        self.checkpoint_activations = checkpoint_activations
        self.use_grad_w = use_grad_w
        self.p2p_backend = p2p_backend
        self.enable_free_events = enable_free_events
        self.include_optimizer = include_optimizer
        self.free_delay = free_delay
        self.partitioned_plan: PartitionedPPPlan | None = None
        self.ordering_strategy = build_ordering_strategy(ordering_strategy)
        self.overlap_ep = overlap_ep
        self.overlap_ep_recompute = overlap_ep_recompute
        self.stage_partitioner = StagePartitioner(
            self.pp_stages_meta,
            self.modules_meta,
            p2p_backend=self.p2p_backend,
            group_by_residual=group_by_residual,
            fuse_embed_head=fuse_embed_head,
            residual_boundary_ops=residual_boundary_ops,
            chunk_partitioning_strategy=chunk_partitioning_strategy,
            fsdp_grouping_strategy=fsdp_grouping_strategy,
            checkpoint_activations=checkpoint_activations,
            checkpointing_exceptions_op_names=checkpointing_exceptions_op_names,
            zero_stage=zero_stage,
        )

    def get_input_tensor_dict(
        self, stage_id: str, type: StageType, source: SourceType
    ) -> dict[SourceType, MetaList]:
        return {source: self.pp_stages_meta[stage_id, type].get_inputs_meta(source)}

    def get_output_tensor_dict(
        self, stage_id: str, type: StageType, source: SourceType
    ) -> dict[SourceType, MetaList]:
        return {source: self.pp_stages_meta[stage_id, type].get_outputs_meta(source)}

    def schedule_as_dict(
        self, schedule: Sequence[Sequence[ScheduleTask | dict[str, Any]]]
    ) -> list[list[dict[str, Any]]]:
        """Convert a schedule of typed tasks to dicts (for serialization)."""
        return [
            [
                step.to_dict() if isinstance(step, ScheduleTask) else step
                for step in rank_schedule
            ]
            for rank_schedule in schedule
        ]

    def build_schedule(
        self, mbs: int = 3, n_chunks: int = 2, dp: bool = False
    ) -> Schedule:
        partitioned_plan = self.stage_partitioner.build(
            n_microbatches=mbs, n_chunks=n_chunks, dp=dp
        )
        self.partitioned_plan = partitioned_plan
        fwd_tasks = self.stage_partitioner.generate_forward_tasks(
            rank_fwd_stages=partitioned_plan.rank_fwd_stages,
            n_microbatches=mbs,
            n_chunks=n_chunks,
        )
        bwd_tasks, gradw_tasks = self.stage_partitioner.generate_backward_tasks(
            rank_bwd_stages=partitioned_plan.rank_bwd_stages,
            rank_grad_w_stages=partitioned_plan.rank_grad_w_stages,
            n_microbatches=mbs,
            n_chunks=n_chunks,
        )
        built_schedule = self.ordering_strategy.order(
            fwd_tasks=fwd_tasks,
            bwd_tasks=bwd_tasks,
            gradw_tasks=gradw_tasks,
            mbs=mbs,
            pp_size=n_chunks,
            overlap_ep=self.overlap_ep,
            overlap_ep_recompute=self.overlap_ep_recompute,
        )
        ScheduleValidator().validate(
            self.pp_stages_meta,
            built_schedule,
            partitioned_plan.fsdp_groups_by_rank,
            n_chunks=n_chunks,
            n_microbatches=mbs,
        )
        if self.include_optimizer:
            built_schedule = [
                [*rank_steps, OptimizerStepTask()] for rank_steps in built_schedule
            ]
        if self.enable_free_events:
            region_last_stages = {
                region.stage_id_list[-1]
                for region in self.stage_partitioner._checkpoint_regions.values()
                if region.stage_id_list
            }
            built_schedule = insert_free_events(
                built_schedule,
                self.pp_stages_meta,
                free_delay=self.free_delay,
                stage_to_checkpoint_region=dict(
                    self.stage_partitioner._stage_id_to_checkpoint_region_key
                ),
                region_last_stages=region_last_stages,
            )
        rank_fwd_modules = partitioned_plan.rank_fwd_modules
        fsdp_groups_by_rank = partitioned_plan.fsdp_groups_by_rank
        if fsdp_groups_by_rank is not None:
            for fwd_modules, fsdp_groups in zip(
                rank_fwd_modules.values(), fsdp_groups_by_rank.values(), strict=False
            ):
                parameter_modules = {
                    module_id
                    for module_id in fwd_modules
                    if module_id in self.modules_meta
                    and any(self.modules_meta[module_id].parameters_meta())
                }
                grouped_modules = {
                    module_id
                    for module_ids in fsdp_groups.values()
                    for module_id in module_ids
                }
                assert parameter_modules <= grouped_modules
        rank_plans = []
        for rank, rank_steps in enumerate(built_schedule):
            rank_fsdp = None
            if partitioned_plan.fsdp_groups_by_rank is not None:
                groups = partitioned_plan.fsdp_groups_by_rank.get(rank, {})
                rank_fsdp = RankFSDPPlan(
                    groups={
                        group_id: FSDPGroupPlan(module_ids=list(module_ids))
                        for group_id, module_ids in groups.items()
                    }
                )
            rank_plans.append(
                PPRankPlan(
                    steps=rank_steps,
                    local_module_ids=list(
                        partitioned_plan.rank_fwd_modules.get(rank, [])
                    ),
                    fsdp=rank_fsdp,
                )
            )
        schedule = Schedule(
            rank_plans=rank_plans,
            n_microbatches=mbs,
            n_chunks=n_chunks,
            name=self.ordering_strategy.name,
            builder_type="native",
            enable_free_events=self.enable_free_events,
        )
        schedule.validate(self.pp_stages_meta, expected_n_chunks=n_chunks)
        self._report_memory(schedule)
        return schedule

    def _report_memory(self, schedule: Schedule) -> None:
        from .memory_tracker import MemoryTracker  # noqa: PLC0415

        report = MemoryTracker(self.pp_stages_meta).track(schedule)
        for rp in report.rank_profiles:
            peak_mb = rp.peak_memory / (1024 * 1024)
            print(f"  [MemoryTracker] Rank {rp.rank}: peak {peak_mb:.1f} MB")
        global_mb = report.global_peak / (1024 * 1024)
        print(f"  [MemoryTracker] Global peak: {global_mb:.1f} MB")
