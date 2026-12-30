from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from ydt_core.experimental.distributed.pipeline_parallel.common import (
    SourceType,
    StageType,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.meta import ModuleMeta

from .task_types import OptimizerStepTask

SCHEDULE_FORMAT_VERSION = 4

if TYPE_CHECKING:
    from ydt_core.experimental.distributed.pipeline_parallel.meta_run.meta import (
        StageMeta,
    )

    from .task_types import ScheduleTask

# ---------------------------------------------------------------------------
# Schedule dataclass
# ---------------------------------------------------------------------------


@dataclass
class FSDPGroupPlan:
    """Rank-local complementary metadata and optional shared-buffer bindings."""

    module_ids: list[str]
    data_buffer_id: str | None = None
    grad_buffer_id: str | None = None
    mesh: Literal["default", "world"] = "default"


@dataclass
class RankFSDPPlan:
    """Complete FSDP runtime metadata for one PP rank."""

    groups: dict[str, FSDPGroupPlan]
    data_buffer_sizes: dict[str, int] = field(default_factory=dict)
    grad_buffer_sizes: dict[str, int] = field(default_factory=dict)

    def _registration_order(self) -> list[tuple[str, FSDPGroupPlan]]:
        # YCCL registers buffers collectively. Keep default groups in schedule
        # order, but make world registration independent of JSON key order.
        return sorted(
            self.groups.items(),
            key=lambda item: item[0] if item[1].mesh == "world" else "",
        )

    def module_groups(self) -> dict[str, list[str]]:
        return {
            group_id: group.module_ids for group_id, group in self._registration_order()
        }

    def group_to_data_buffer(self) -> dict[str, str]:
        return {
            group_id: group.data_buffer_id
            for group_id, group in self._registration_order()
            if group.data_buffer_id is not None
        }

    def group_to_grad_buffer(self) -> dict[str, str]:
        return {
            group_id: group.grad_buffer_id
            for group_id, group in self._registration_order()
            if group.grad_buffer_id is not None
        }

    def world_buffer_layout(self) -> dict[tuple[str, tuple[str, ...]], int]:
        layout = {}
        for kind, bindings, sizes in (
            ("data", self.group_to_data_buffer(), self.data_buffer_sizes),
            ("grad", self.group_to_grad_buffer(), self.grad_buffer_sizes),
        ):
            # Buffer names are rank-local. Compare the groups sharing each slot.
            slots: dict[str, list[str]] = {}
            for group_id, buffer_id in bindings.items():
                slots.setdefault(buffer_id, []).append(group_id)
            for buffer_id, members in slots.items():
                meshes = {self.groups[key].mesh for key in members}
                if len(meshes) > 1:
                    raise ValueError("World FSDP buffers cannot span different meshes")
                if "world" in meshes:
                    if buffer_id not in sizes:
                        raise ValueError(
                            f"Unknown world FSDP {kind} buffer {buffer_id!r}"
                        )
                    layout[kind, tuple(members)] = sizes[buffer_id]
        return layout

    def validate(self) -> None:  # noqa: PLR0912
        if not self.groups:
            raise ValueError("RankFSDPPlan.groups must not be empty")
        referenced_data_buffers: set[str] = set()
        referenced_grad_buffers: set[str] = set()
        for group_id, group in self.groups.items():
            if group.mesh not in ("default", "world"):
                raise ValueError(f"Unknown FSDP mesh {group.mesh!r}")
            if not group_id:
                raise ValueError("FSDP group IDs must not be empty")
            if not group.module_ids:
                raise ValueError(
                    f"FSDP group {group_id!r} must contain module metadata"
                )
            if len(group.module_ids) != len(set(group.module_ids)):
                raise ValueError(f"FSDP group {group_id!r} has duplicate module IDs")
            if group.data_buffer_id is not None:
                if not group.data_buffer_id:
                    raise ValueError(
                        f"FSDP group {group_id!r} has an empty data buffer ID"
                    )
                referenced_data_buffers.add(group.data_buffer_id)
                if group.data_buffer_id not in self.data_buffer_sizes:
                    raise ValueError(
                        f"FSDP group {group_id!r} references unknown data buffer "
                        f"{group.data_buffer_id!r}"
                    )
            if group.grad_buffer_id is not None:
                if not group.grad_buffer_id:
                    raise ValueError(
                        f"FSDP group {group_id!r} has an empty gradient buffer ID"
                    )
                referenced_grad_buffers.add(group.grad_buffer_id)
                if group.grad_buffer_id not in self.grad_buffer_sizes:
                    raise ValueError(
                        f"FSDP group {group_id!r} references unknown gradient buffer "
                        f"{group.grad_buffer_id!r}"
                    )
        unused_data_buffers = self.data_buffer_sizes.keys() - referenced_data_buffers
        unused_grad_buffers = self.grad_buffer_sizes.keys() - referenced_grad_buffers
        if unused_data_buffers or unused_grad_buffers:
            raise ValueError(
                "Unreferenced FSDP buffers: "
                f"data={sorted(unused_data_buffers)}, "
                f"grad={sorted(unused_grad_buffers)}"
            )
        invalid_data_sizes = {
            buffer_id: size
            for buffer_id, size in self.data_buffer_sizes.items()
            if size <= 0
        }
        invalid_grad_sizes = {
            buffer_id: size
            for buffer_id, size in self.grad_buffer_sizes.items()
            if size <= 0
        }
        if invalid_data_sizes or invalid_grad_sizes:
            raise ValueError(
                "FSDP buffer sizes must be positive: "
                f"data={invalid_data_sizes}, grad={invalid_grad_sizes}"
            )


@dataclass
class PPRankPlan:
    """All schedule and model-construction data specific to one PP rank."""

    steps: list[ScheduleTask]
    local_module_ids: list[str]
    fsdp: RankFSDPPlan | None = None

    def local_module_ids_set(self) -> set[str]:
        return set(self.local_module_ids)

    def fsdp_group_param_ids(self) -> dict[str, list[int]] | None:  # noqa: PLR0912
        """Derive exact FSDP group membership from local FSDP tasks."""
        from .task_types import FSDPTask  # noqa: PLC0415

        if self.fsdp is None:
            if any(isinstance(task, FSDPTask) for task in self.steps):
                raise ValueError("Rank plan without FSDP metadata contains FSDP tasks")
            return None
        self.fsdp.validate()
        group_param_ids: dict[str, list[int]] = {}
        group_grad_ids: dict[str, list[int]] = {}
        parameter_to_group: dict[int, str] = {}
        for task in self.steps:
            if not isinstance(task, FSDPTask):
                continue
            if task.fsdp_group_id not in self.fsdp.groups:
                raise ValueError(
                    f"FSDP task references unknown group {task.fsdp_group_id!r}"
                )
            tensor_ids = [tensor_id for tensor_id, _ in task.tensor_ids]
            if not tensor_ids:
                raise ValueError(
                    f"FSDP group {task.fsdp_group_id!r} has an empty "
                    f"{task.type.name} task"
                )
            if len(tensor_ids) != len(set(tensor_ids)):
                raise ValueError(
                    f"FSDP group {task.fsdp_group_id!r} has duplicate tensor IDs "
                    f"in its {task.type.name} task: {tensor_ids}"
                )
            if task.type == StageType.REDUCE:
                previous_ids = group_grad_ids.setdefault(task.fsdp_group_id, tensor_ids)
                if previous_ids != tensor_ids:
                    raise ValueError(
                        f"Inconsistent gradient IDs for FSDP group "
                        f"{task.fsdp_group_id!r}: {previous_ids} != {tensor_ids}"
                    )
                continue
            if task.type not in (StageType.UNSHARD, StageType.RESHARD):
                continue
            previous_ids = group_param_ids.setdefault(task.fsdp_group_id, tensor_ids)
            if previous_ids != tensor_ids:
                raise ValueError(
                    f"Inconsistent parameter IDs for FSDP group "
                    f"{task.fsdp_group_id!r}: {previous_ids} != {tensor_ids}"
                )
            for parameter_id in tensor_ids:
                previous_group = parameter_to_group.setdefault(
                    parameter_id, task.fsdp_group_id
                )
                if previous_group != task.fsdp_group_id:
                    raise ValueError(
                        f"Parameter {parameter_id} belongs to multiple FSDP "
                        f"groups: {previous_group!r}, {task.fsdp_group_id!r}"
                    )
        missing_groups = set(self.fsdp.groups) - group_param_ids.keys()
        unknown_groups = group_param_ids.keys() - set(self.fsdp.groups)
        if missing_groups or unknown_groups:
            raise ValueError(
                "FSDP group/task mismatch: "
                f"missing UNSHARD groups={sorted(missing_groups)}, "
                f"unknown task groups={sorted(unknown_groups)}"
            )
        return group_param_ids

    def validate(
        self,
        pp_stages_meta: dict[tuple[str, StageType], StageMeta],
        *,
        rank: int | None = None,
    ) -> None:
        """Validate the complete rank-local schedule and FSDP contract."""
        from .task_types import ModelStageTask  # noqa: PLC0415

        rank_label = f" on rank {rank}" if rank is not None else ""
        if len(self.local_module_ids) != len(set(self.local_module_ids)):
            raise ValueError(f"Duplicate local module IDs{rank_label}")
        model_stage_metas = []
        for task in self.steps:
            if not isinstance(task, ModelStageTask) or task.type not in (
                StageType.FORWARD,
                StageType.BACKWARD,
                StageType.GRAD_W,
                StageType.FORWARD_NO_GRAD,
            ):
                continue
            metadata_stage_type = (
                StageType.FORWARD
                if task.type == StageType.FORWARD_NO_GRAD
                else task.type
            )
            stage_meta = pp_stages_meta.get((task.stage_id, metadata_stage_type))
            if stage_meta is None:
                raise ValueError(
                    f"Schedule references unknown {task.type.name} stage "
                    f"{task.stage_id!r}{rank_label}"
                )
            if stage_meta.module_id not in self.local_module_ids:
                raise ValueError(
                    f"Stage {task.stage_id!r} references non-local module "
                    f"{stage_meta.module_id!r}{rank_label}"
                )
            for argument in (
                *stage_meta.args_meta.leaves,
                *stage_meta.kwargs_meta.leaves,
            ):
                if (
                    isinstance(argument, ModuleMeta)
                    and argument.id not in self.local_module_ids
                ):
                    raise ValueError(
                        f"Stage {task.stage_id!r} references non-local module argument "
                        f"{argument.id!r}{rank_label}"
                    )
            model_stage_metas.append((task, stage_meta))
        group_param_ids = self.fsdp_group_param_ids()
        if group_param_ids is None:
            return
        assert self.fsdp is not None
        unknown_module_ids = {
            module_id
            for group in self.fsdp.groups.values()
            for module_id in group.module_ids
            if module_id not in self.local_module_ids
        }
        if unknown_module_ids:
            raise ValueError(
                f"FSDP groups reference non-local modules{rank_label}: "
                f"{sorted(unknown_module_ids)}"
            )
        parameter_to_group = {
            parameter_id: group_id
            for group_id, parameter_ids in group_param_ids.items()
            for parameter_id in parameter_ids
        }
        for task, stage_meta in model_stage_metas:
            missing_parameter_ids = [
                tensor.id
                for tensor in stage_meta.get_input_tensors_meta(SourceType.PARAM)
                if tensor.id not in parameter_to_group
            ]
            if missing_parameter_ids:
                raise ValueError(
                    f"Stage {task.stage_id!r} has PARAM inputs missing from FSDP "
                    f"groups{rank_label}: {missing_parameter_ids}"
                )


@dataclass
class Schedule:
    """Global schedule configuration and one complete plan per PP rank."""

    rank_plans: list[PPRankPlan]
    n_microbatches: int
    n_chunks: int
    name: str
    enable_free_events: bool = False
    format_version: int = SCHEDULE_FORMAT_VERSION
    builder_type: str | None = None

    def rank_plan(self, rank: int) -> PPRankPlan:
        if not 0 <= rank < len(self.rank_plans):
            raise ValueError(
                f"PP rank {rank} is out of range for {len(self.rank_plans)} plans"
            )
        return self.rank_plans[rank]

    def validate_optimizer_steps(self) -> None:
        counts = set()
        for rank, plan in enumerate(self.rank_plans):
            optimizer_steps = [
                task for task in plan.steps if isinstance(task, OptimizerStepTask)
            ]
            if any(task.type != StageType.OPTIMIZER_STEP for task in optimizer_steps):
                raise ValueError(f"Invalid optimizer step task on rank {rank}")
            counts.add(len(optimizer_steps))
        if len(counts) > 1:
            raise ValueError("Optimizer task counts must match across PP ranks")

    def validate_mesh_groups(self) -> None:
        from .task_types import FSDPTask  # noqa: PLC0415

        signatures = []
        default_params: set[int] = set()
        for rank, plan in enumerate(self.rank_plans):
            groups = plan.fsdp.groups if plan.fsdp is not None else {}
            world_groups = {
                key: tuple(group.module_ids)
                for key, group in groups.items()
                if group.mesh == "world"
            }
            collectives = []
            local_params: set[int] = set()
            for task in plan.steps:
                if not isinstance(task, FSDPTask):
                    continue
                if task.fsdp_group_id in world_groups:
                    collectives.append(
                        (task.type, task.fsdp_group_id, tuple(task.tensor_ids))
                    )
                elif task.type in (StageType.UNSHARD, StageType.RESHARD):
                    local_params.update(tid for tid, _ in task.tensor_ids)
            if shared := default_params & local_params:
                raise ValueError(
                    f"Parameters {sorted(shared)} in default FSDP groups on PP rank "
                    f"{rank} also belong to another PP rank. Use the world mesh "
                    "for replicated parameters."
                )
            default_params.update(local_params)
            layout = (
                plan.fsdp.world_buffer_layout() if world_groups and plan.fsdp else {}
            )
            signatures.append((world_groups, collectives, layout))
        if signatures and any(value != signatures[0] for value in signatures[1:]):
            raise ValueError(
                "World FSDP groups, buffer layouts and collective order must match on all PP ranks"
            )

    def validate(
        self,
        pp_stages_meta: dict[tuple[str, StageType], StageMeta],
        *,
        expected_n_chunks: int | None = None,
    ) -> None:
        if self.format_version != SCHEDULE_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported runtime schedule version {self.format_version}"
            )
        if not self.rank_plans:
            raise ValueError("Schedule.rank_plans must not be empty")
        if self.n_chunks != len(self.rank_plans):
            raise ValueError(
                f"Schedule rank count mismatch: n_chunks={self.n_chunks}, "
                f"rank_plans={len(self.rank_plans)}"
            )
        if expected_n_chunks is not None and self.n_chunks != expected_n_chunks:
            raise ValueError(
                f"Schedule PP world-size mismatch: expected {expected_n_chunks}, "
                f"got {self.n_chunks}"
            )
        self.validate_optimizer_steps()
        self.validate_mesh_groups()
        for rank, rank_plan in enumerate(self.rank_plans):
            rank_plan.validate(pp_stages_meta, rank=rank)
