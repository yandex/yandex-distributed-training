from __future__ import annotations

import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal

import attrs
import torch
import torch.distributed as dist
from torch.nn.modules.module import Module

from ydt_core.experimental.distributed.pp_artifacts import (
    build_pp_schedule as build_pp_schedule,
)

from .common import (
    DTYPE_MAP,
    StageControllerMode,
    StageType,
)
from .tensor_ops import (
    TensorOperations as TensorOperations,  # noqa: TC001 - public export
)
from .tensor_ops import TensorOperationsBuilder as TensorOperationsBuilder
from .tensor_ops import TensorOps as TensorOps

if TYPE_CHECKING:
    from collections.abc import Callable

    from ydt_core.distributed.parallel_dims import ParallelDims
    from ydt_core.experimental.nn.models.pp_model import PPModel

    from .meta_run.meta_object_manager import PPMetaObjectsInfo
    from .schedule_builders import PPRankPlan, Schedule
    from .schedule_runner.schedule_runner import ScheduleRunner


from .configuration import (
    BuildScheduleSource as BuildScheduleSource,
)
from .configuration import (
    LoadScheduleSource as LoadScheduleSource,
)
from .configuration import (
    NativeScheduleConfig as NativeScheduleConfig,
)
from .configuration import (
    PPConfig as PPConfig,
)
from .configuration import (
    PPProfilingConfig as PPProfilingConfig,
)
from .configuration import (
    PPRuntimeConfig as PPRuntimeConfig,
)
from .configuration import (
    PPScheduleConfig as PPScheduleConfig,
)
from .configuration import (
    ScheduleBuilderConfig as ScheduleBuilderConfig,
)

# isort: split

# Distributed initialization imports PPConfig and breaks the runtime/FP8 import cycle.
import ydt_core.distributed  # noqa: F401

from .meta_run import StageController, meta_run, pp_meta_io  # noqa: F401
from .runtime import PPExecution as PPExecution
from .runtime import PPInitializer as PPInitializer
from .schedule_builders import ScheduleValidator
from .schedule_builders.native.schedule_builder import ScheduleBuilder
from .schedule_builders.task_types import (
    ModelStageTask,
    schedule_from_dict,
    schedule_to_dict,
)
from .schedule_builders.validation import ScheduleValidationError, validate_schedule
from .schedule_runner.builder import PPScheduleRunnerBuilder

# ---------------------------------------------------------------------------
# Orchestration helpers
# ---------------------------------------------------------------------------


def get_param_dtype(optimizations: Any) -> torch.dtype:
    """Resolve param_dtype from an optimizations config."""
    parallelism = getattr(optimizations, "parallelism", None)
    fsdp_config = getattr(parallelism, "fsdp", None) if parallelism else None
    param_dtype_str = (
        fsdp_config.mp_policy.param_dtype if fsdp_config is not None else None
    )
    if param_dtype_str is None:
        param_dtype_str = "float32"
    return DTYPE_MAP[param_dtype_str]


def _build_registered_schedule(
    meta_object_info: PPMetaObjectsInfo, builder: ScheduleBuilderConfig
) -> Schedule:
    from .schedule_builders.registration import build_schedule  # noqa: PLC0415

    # Local profiling timings can produce incompatible partitions across ranks.
    distributed = dist.is_initialized() and dist.get_world_size() > 1
    if distributed and dist.get_rank() != 0:
        payload: list[dict[str, Any] | str | None] = [None]
        dist.broadcast_object_list(payload, src=0)
        result = payload[0]
        if isinstance(result, str):
            raise RuntimeError(result)
        assert result is not None
        return schedule_from_dict(result)

    try:
        with TemporaryDirectory(prefix="pp-schedule-") as directory:
            path = Path(directory) / "meta_info.json"
            pp_meta_io.save(meta_object_info, path)
            schedule = build_schedule(path, builder)
        if distributed:
            serialized = schedule_to_dict(schedule)
    except Exception as exc:
        if distributed:
            message = f"Schedule build failed on rank 0: {type(exc).__name__}: {exc}"
            dist.broadcast_object_list([message], src=0)
        raise
    if distributed:
        dist.broadcast_object_list([serialized], src=0)
    return schedule


def _build_pp_schedule(
    pp_config: PPConfig,
    meta_object_info: PPMetaObjectsInfo,
    parallel_dims: ParallelDims,
    *,
    fsdp_enabled: bool = False,
    load: Callable[[str], Schedule],
    save: Callable[[Schedule, str], None],
) -> Schedule:
    """Build and validate a schedule; injected I/O handles non-local storage.

    All ranks call ``save`` so the storage adapter can propagate write failures.
    """
    pp_group: dist.ProcessGroup | None = None
    if parallel_dims.pp_enabled:
        pp_group = parallel_dims.meshes["pp"].get_group()
    pp_world_size = dist.get_world_size(pp_group) if pp_group is not None else 1
    dp_size = parallel_dims.dp

    sc = pp_config.schedule_config or PPScheduleConfig()
    source = sc.source
    if isinstance(source, LoadScheduleSource):
        schedule = load(source.path)
    elif isinstance(source, BuildScheduleSource):
        builder = source.builder
        if isinstance(builder, NativeScheduleConfig):
            options = attrs.asdict(builder)
            schedule_builder = ScheduleBuilder(
                meta_object_info.pp_stages_meta,
                meta_object_info.modules_meta,
                **options,
            )
            schedule = schedule_builder.build_schedule(
                mbs=pp_config.n_microbatches,
                n_chunks=pp_world_size,
                dp=fsdp_enabled or dp_size > 1,
            )
            schedule.builder_type = "native"
        elif isinstance(builder, ScheduleBuilderConfig):
            schedule = _build_registered_schedule(meta_object_info, builder)
        else:
            raise TypeError(
                f"Unsupported schedule builder config: {type(builder).__name__}"
            )
    else:
        raise TypeError(f"Unsupported schedule source: {type(source).__name__}")

    if schedule.n_microbatches != pp_config.n_microbatches:
        raise ValueError(
            f"Schedule microbatch count {schedule.n_microbatches} does not match "
            f"PPConfig.n_microbatches={pp_config.n_microbatches}"
        )
    schedule.validate(meta_object_info.pp_stages_meta, expected_n_chunks=pp_world_size)
    fsdp_groups_by_rank = (
        {
            rank: rank_plan.fsdp.module_groups()
            for rank, rank_plan in enumerate(schedule.rank_plans)
            if rank_plan.fsdp is not None
        }
        if any(rank_plan.fsdp is not None for rank_plan in schedule.rank_plans)
        else None
    )
    ScheduleValidator().validate(
        meta_object_info.pp_stages_meta,
        [rank_plan.steps for rank_plan in schedule.rank_plans],
        fsdp_groups_by_rank,
        n_chunks=schedule.n_chunks,
        n_microbatches=schedule.n_microbatches,
    )

    # Serialization propagates dynamic-group metadata just as persisted meta runs do.
    report = validate_schedule(
        pp_meta_io.serialize(meta_object_info), schedule_to_dict(schedule)
    )
    if not report.ok:
        raise ScheduleValidationError(report)
    for issue in report.warnings:
        logging.getLogger(__name__).warning("%s: %s", issue.code, issue.message)

    if sc.save_path:
        save(schedule, sc.save_path)
    return schedule


def get_pp_local_rank(parallel_dims: ParallelDims) -> int:
    """Return the PP-local rank (0 when PP is disabled)."""
    if parallel_dims.pp_enabled:
        pp_group = parallel_dims.meshes["pp"].get_group()
        return dist.get_rank(pp_group)
    return 0


def build_schedule_runner(
    *,
    model: PPModel,
    meta_object_info: PPMetaObjectsInfo,
    schedule: Schedule,
    rank_plan: PPRankPlan,
    parallel_dims: ParallelDims,
    device: torch.device,
    debug_mode: bool = False,
    p2p_process_group_strategy: Literal["pairwise", "directional"] = "pairwise",
    p2p_nccl_max_ctas: int | None = None,
    tensor_operations: TensorOperations | None = None,
) -> ScheduleRunner:
    """Build a ScheduleRunner by linking a PPModel's modules into stages."""
    if tensor_operations is None:
        from ydt_core.experimental.distributed.pp_tensor_ops import (  # noqa: PLC0415
            build_ydt_tensor_operations,
        )

        tensor_operations = build_ydt_tensor_operations()
    # Resolve bare "cuda" to the current device (e.g. cuda:3).
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    builder = PPScheduleRunnerBuilder(
        meta_object_info=meta_object_info,
        parallel_dims=parallel_dims,
        tensor_operations=tensor_operations,
    )
    local_rank = get_pp_local_rank(parallel_dims)
    if schedule.rank_plan(local_rank) is not rank_plan:
        raise ValueError(
            "build_schedule_runner received a rank plan that does not belong "
            f"to local PP rank {local_rank}"
        )
    loss_meta = meta_object_info.get_loss_tensor_meta()
    assert loss_meta.producer_stage is not None
    loss_stage, _ = loss_meta.producer_stage
    loss_placements = {
        (rank, task.micro_batch_idx)
        for rank, plan in enumerate(schedule.rank_plans)
        for task in plan.steps
        if isinstance(task, ModelStageTask)
        and task.type == StageType.FORWARD
        and task.stage_id == loss_stage
    }
    loss_ranks = {rank for rank, _ in loss_placements}
    if len(loss_ranks) != 1:
        raise ValueError("The loss-producing stage must belong to exactly one PP rank")
    loss_rank = loss_ranks.pop()
    if loss_placements != {(loss_rank, mb) for mb in range(schedule.n_microbatches)}:
        raise ValueError("The schedule must produce the loss for every microbatch")
    shape_broadcast_order = builder._build_shape_broadcast_order(schedule.rank_plans)
    runner = builder.build(
        rank_plan=rank_plan,
        device=device,
        pp_rank=local_rank,
        loss_rank=loss_rank,
        n_microbatches=schedule.n_microbatches,
        enable_free_events=schedule.enable_free_events,
        shape_broadcast_order=shape_broadcast_order,
        modules=dict[str, Module](model._pp_modules_flat),
        stream_manager=model.stream_manager,
        fsdp_providers=model.fsdp_providers,
        debug_mode=debug_mode,
        p2p_process_group_strategy=p2p_process_group_strategy,
        p2p_nccl_max_ctas=p2p_nccl_max_ctas,
    )
    StageController().set_mode(StageControllerMode.RUN)
    return runner
