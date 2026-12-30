from __future__ import annotations

import contextlib
from dataclasses import fields, is_dataclass
from typing import TYPE_CHECKING, Any, TextIO

import torch
import torch.distributed as dist

from ydt_core.experimental.distributed.pipeline_parallel.common import (
    SourceType,
    StageType,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.utils import (
    flatten_named_leaves,
)
from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders.task_types import (
    DropTensorTask,
    FSDPTask,
    ModelStageTask,
    OptimizerStepTask,
    P2PTask,
    ScheduleTask,
)

from .instance import (
    CPUObjectInstance,
    ModuleInstance,
    StreamEventStats,
    StreamEventTracker,
    TensorInstance,
    WaitEdgeRecord,
    track_schedule_index,
)
from .instance_object_manager import OPTIMIZER_STAGE_KEY
from .stages import (
    StageInstance,
    StageOptimizer,
    _FSDPStageInstanceBase,
    _ModelStageInstanceBase,
    _P2PStageInstanceBase,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from contextlib import AbstractContextManager

    from ydt_core.experimental.distributed.pipeline_parallel.fsdp import (
        PPFSDPOpProvider,
    )
    from ydt_core.lr_scheduler import LambdaLRGroup

    from .context import StageContext
    from .instance_object_manager import PPInstanceObjectsInfo
    from .shape_manager import DynamicShapeManager
    from .stream_manager import StreamManager


def _batch_fields(batch: object) -> dict[str, Any]:
    if not is_dataclass(batch) or isinstance(batch, type):
        raise TypeError("Pipeline batches must be dataclass instances")
    return {field.name: getattr(batch, field.name) for field in fields(batch)}


def get_rank(group: dist.ProcessGroup | None) -> int:
    """Gets the rank of the current process."""
    if group is not None:
        return dist.get_rank(group)
    return 0  # Default to rank 0 for single-process runs


class ScheduleRunner:
    """Runs a PP schedule: holds stages, contexts, and modules for this rank.

    Built by PPScheduleRunnerBuilder; do not construct and init by hand.
    After build, use run_schedule(), named_parameters(), get_losses(), etc.
    """

    def __init__(
        self,
        stage_contexts: dict[tuple[str, int], StageContext] | None = None,
        dynamic_shape_manager: DynamicShapeManager | None = None,
        fsdp_providers: dict[str, PPFSDPOpProvider] | None = None,
        schedule: list[ScheduleTask] | None = None,
        schedule_stage_list: Sequence[StageInstance | None] | None = None,
        n_microbatches: int | None = None,
        device: torch.device | None = None,
        group: dist.ProcessGroup | None = None,
        debug_mode: bool = False,
        *,
        loss_tensor_id: int | None = None,
        loss_rank: int = 0,
        instance_objects_info: PPInstanceObjectsInfo,
        stream_manager: StreamManager,
    ) -> None:
        if instance_objects_info is None or stream_manager is None:
            raise ValueError(
                "ScheduleRunner requires instance objects and a stream manager"
            )
        self.fsdp_providers = fsdp_providers
        self.group = group
        self.loss_tensor_id = loss_tensor_id
        self.loss_rank = loss_rank
        self._losses: dict[int, torch.Tensor] = {}
        self.stage_contexts = stage_contexts or {}
        self.instance_objects_info = instance_objects_info
        self.stream_manager = stream_manager
        self.dynamic_shape_manager = dynamic_shape_manager
        self.schedule = schedule or []
        self.schedule_stage_list = list(schedule_stage_list or [])
        self.n_microbatches = n_microbatches
        self.device = device
        self.stages = instance_objects_info.stage_instances
        self._kwargs_bindings = self._build_kwargs_bindings()
        self._unused_recompute_outputs = self._find_unused_recompute_outputs()
        self._failed = False
        optimizer_stage = self.stages.get(OPTIMIZER_STAGE_KEY)
        assert optimizer_stage is None or isinstance(optimizer_stage, StageOptimizer)
        self._optimizer_stage = optimizer_stage
        if self.has_optimizer_stage != any(
            isinstance(task, OptimizerStepTask) for task in self.schedule
        ):
            raise ValueError("Optimizer tasks and registered optimizer stage disagree")
        self._debug_mode: bool | None = None
        self.set_debug_mode(debug_mode)

    def set_debug_mode(self, enabled: bool) -> None:
        if self._debug_mode == enabled:
            return
        self._debug_mode = enabled
        for stage in self.schedule_stage_list:
            if stage is not None:
                stage.debug_mode = enabled
        for instance in self.instance_objects_info.tensor_instances.values():
            instance.debug_mode = enabled
            instance.readiness_tracker.debug_mode = enabled
        for storage in self.instance_objects_info.storage_instances.values():
            storage.debug_mode = enabled
            storage.usage_tracker.debug_mode = enabled

    def _find_unused_recompute_outputs(self) -> dict[int, frozenset[int]]:
        schedule = self.schedule or []
        if len(schedule) != len(self.schedule_stage_list):
            return {}
        first_forward: dict[tuple[str, int], int] = {}
        for index, task in enumerate(schedule):
            if isinstance(task, ModelStageTask) and task.type == StageType.FORWARD:
                stage_key = (task.stage_id, task.micro_batch_idx)
                first_forward.setdefault(stage_key, index)

        # Reverse liveness: membership means the next access is an explicit drop.
        dropped_next: set[TensorInstance] = set()
        unused = {}
        for index in reversed(range(len(schedule))):
            task = schedule[index]
            if isinstance(task, OptimizerStepTask):
                continue
            if isinstance(task, DropTensorTask):
                for key in task.tensors_to_drop:
                    instance = self.instance_objects_info.tensor_instances.get(key)
                    if instance is not None:
                        dropped_next.add(instance)
                continue
            if isinstance(task, (P2PTask, FSDPTask)):
                refs = (
                    task.send_tensors + task.recv_tensors
                    if isinstance(task, P2PTask)
                    else task.tensor_ids
                )
                dropped_next.difference_update(
                    instance
                    for tensor_id, microbatch in refs
                    if microbatch is not None
                    if (
                        instance := self.instance_objects_info.tensor_instances.get(
                            (tensor_id, microbatch)
                        )
                    )
                    is not None
                )
                continue
            if not isinstance(task, ModelStageTask):
                dropped_next.clear()
                continue
            stage = self.schedule_stage_list[index]
            assert isinstance(stage, _ModelStageInstanceBase)
            outputs = [
                instance
                for instances in stage.output_dict.values()
                for instance in instances
                if isinstance(instance, TensorInstance)
            ]
            if (
                task.type == StageType.FORWARD
                and first_forward[(task.stage_id, task.micro_batch_idx)] != index
                and stage.stage_requires_grad
            ):
                skipped = frozenset(
                    instance.id
                    for instance in outputs
                    if instance in dropped_next
                    and instance.tensor_meta.source == SourceType.FWD_OUTPUT
                    and instance.tensor_meta.is_floating_point
                    and instance.tensor_meta.shape
                    and not instance.is_input
                    and not any(
                        other is not instance
                        and other.storage_instance is instance.storage_instance
                        for other in outputs
                    )
                )
                if skipped:
                    unused[index] = skipped
            dropped_next.difference_update(outputs)
            dropped_next.difference_update(
                instance
                for instances in stage.input_dict.values()
                for instance in instances
                if isinstance(instance, TensorInstance)
            )
            # Args/kwargs may contain a reader absent from inputs_meta_dict.
            dropped_next.difference_update(
                instance
                for collection in (stage.args_instances, stage.kwargs_instances)
                for instance in collection.leaves
                if isinstance(instance, TensorInstance)
            )
        return unused

    def _build_kwargs_bindings(
        self,
    ) -> list[tuple[TensorInstance | CPUObjectInstance | ModuleInstance, int, str]]:
        bindings: list[
            tuple[TensorInstance | CPUObjectInstance | ModuleInstance, int, str]
        ] = []
        seen = set()
        for stage_key, stage in self.stages.items():
            _, _, micro_batch_idx = stage_key
            if not isinstance(stage, _ModelStageInstanceBase):
                continue
            for instance in stage.kwargs_instances.leaves:
                if not instance.var_names:
                    continue
                source_key = instance.var_names[0]
                binding_key = (id(instance), micro_batch_idx, source_key)
                if binding_key in seen:
                    continue
                seen.add(binding_key)
                bindings.append((instance, micro_batch_idx, source_key))
        return bindings

    @property
    def has_optimizer_stage(self) -> bool:
        return self._optimizer_stage is not None

    def bind_optimizer_stage(
        self,
        *,
        optimizers: Sequence[torch.optim.Optimizer],
        lr_scheduler: LambdaLRGroup,
        max_grad_norm: float,
        wait_for_checkpoint_staging: Callable[[], None],
        optimizer_context: Callable[[], AbstractContextManager[Any]] | None = None,
    ) -> None:
        if self._optimizer_stage is None:
            raise ValueError("PP schedule has no optimizer task to bind")
        self._optimizer_stage.bind(
            optimizers=optimizers,
            lr_scheduler=lr_scheduler,
            max_grad_norm=max_grad_norm,
            wait_for_checkpoint_staging=wait_for_checkpoint_staging,
            optimizer_context=optimizer_context,
        )

    def named_parameters(
        self, recurse: bool = True
    ) -> Iterator[tuple[str, torch.nn.Parameter]]:
        for _, module_instance in self.instance_objects_info.module_instances_items():
            module = module_instance.retrieve()
            if hasattr(module, "named_parameters"):
                prefix = getattr(module_instance.module_meta, "prefix", "")
                yield from module.named_parameters(prefix, recurse=recurse)

    def parameters(self, recurse: bool = True) -> Iterator[torch.nn.Parameter]:
        for _, param in self.named_parameters(recurse):
            yield param

    def modules(self) -> Iterator[torch.nn.Module]:
        for _, module in self.named_modules():
            yield module

    def named_modules(self) -> Iterator[tuple[str, torch.nn.Module]]:
        for _, module_instance in self.instance_objects_info.module_instances_items():
            module = module_instance.retrieve()
            prefix = getattr(module_instance.module_meta, "prefix", "")
            if hasattr(module, "named_modules"):
                yield from module.named_modules(prefix=prefix)

    def named_children(self) -> Iterator[tuple[str, torch.nn.Module]]:
        for _, module_instance in self.instance_objects_info.module_instances_items():
            name = getattr(module_instance.module_meta, "prefix", "")
            yield name, module_instance.retrieve()

    def init_inputs(
        self,
        batches: Sequence[object],
        extra_inputs: list[dict[str, object]] | None = None,
        *,
        flat_by_mbs: list[dict[str, object]] | None = None,
        skip_instance_ids: set[int] | None = None,
    ) -> None:
        # Flatten each batch the same way register_batch_inputs did at meta time,
        # so an is_input instance's var_name (e.g. "input_ids", or "lengths" for a
        # SequenceData field) maps to the right leaf value.
        if flat_by_mbs is None:
            flat_by_mbs = [
                dict(flatten_named_leaves(_batch_fields(b))) for b in batches
            ]
            if extra_inputs is not None:
                if len(extra_inputs) != len(batches):
                    raise ValueError(
                        "extra_inputs and batches must contain the same number of microbatches"
                    )
                for flat_inputs, inputs in zip(flat_by_mbs, extra_inputs, strict=True):
                    flat_inputs.update(flatten_named_leaves(inputs))
        elif len(flat_by_mbs) != len(batches):
            raise ValueError(
                "flat_by_mbs and batches must contain the same number of microbatches"
            )
        skip_instance_ids = skip_instance_ids or set()
        for key, inst in self.instance_objects_info.tensor_instances.items():
            _, micro_batch_idx = key
            if id(inst) not in skip_instance_ids and inst.is_input and inst.var_names:
                value = flat_by_mbs[micro_batch_idx].get(inst.var_names[0])
                if value is not None:
                    assert isinstance(value, torch.Tensor)
                    inst.store(value)
        for key, cpu_inst in self.instance_objects_info.cpu_object_instances.items():
            _, micro_batch_idx = key
            if (
                id(cpu_inst) not in skip_instance_ids
                and cpu_inst.is_input
                and cpu_inst.var_names
            ):
                value = flat_by_mbs[micro_batch_idx].get(cpu_inst.var_names[0])
                if value is not None:
                    cpu_inst.store(value)

    def run_stage(self, task: ScheduleTask, stage_idx: int) -> None:
        """Dispatch a single schedule step by task type."""
        with track_schedule_index(stage_idx):
            if isinstance(task, DropTensorTask):
                self._run_drop_tensor(task.tensors_to_drop)
                return

            # Get pre-created stage instance from the schedule-indexed list
            stage = self.schedule_stage_list[stage_idx]

            if isinstance(task, ModelStageTask):
                assert isinstance(stage, _ModelStageInstanceBase)
                ctx = self.stage_contexts[(task.stage_id, task.micro_batch_idx)]
                skipped = self._unused_recompute_outputs.get(stage_idx, frozenset())
                if skipped:
                    stage.run(ctx, skip_output_ids=skipped)
                else:
                    stage.run(ctx)
                if task.type == StageType.FORWARD:
                    self.register_losses(stage, task.micro_batch_idx)
            elif isinstance(task, (P2PTask, FSDPTask, OptimizerStepTask)):
                assert isinstance(
                    stage,
                    (
                        _P2PStageInstanceBase,
                        _FSDPStageInstanceBase,
                        StageOptimizer,
                    ),
                )
                stage.run()
            else:
                raise TypeError(f"Unsupported schedule task: {task!r}")

    def register_losses(
        self, stage: _ModelStageInstanceBase, micro_batch_idx: int
    ) -> None:
        for output in stage.output_dict[SourceType.FWD_OUTPUT]:
            if (
                isinstance(output, TensorInstance)
                and output.id == self.loss_tensor_id
                and micro_batch_idx not in self._losses
            ):
                # Keep the scalar result even if the schedule drops its storage.
                with self.stream_manager.compute_stream:
                    self._losses[micro_batch_idx] = (
                        output.require_tensor(stream=self.stream_manager.compute_stream)
                        .detach()
                        .clone()
                    )
                    output.register_usage_event(self.stream_manager.compute_stream)

    def _event_trackers(self) -> Iterator[StreamEventTracker]:
        for tensor_instance in self.instance_objects_info.tensor_instances.values():
            yield tensor_instance.readiness_tracker
        for storage_instance in self.instance_objects_info.storage_instances.values():
            yield storage_instance.usage_tracker

    def snapshot_event_stats(self) -> dict[str, StreamEventStats]:
        totals = {
            "readiness": [0, 0, 0, 0, 0, 0],
            "usage": [0, 0, 0, 0, 0, 0],
        }
        for tracker in self._event_trackers():
            stats = tracker.snapshot_stats()
            values = totals[tracker.kind]
            values[0] += stats.recorded
            values[1] += stats.waits_enqueued
            values[2] += stats.same_stream_skipped
            values[3] += stats.already_observed_skipped
            values[4] += stats.source_records_replaced
            values[5] += stats.lifetime_resets
        return {kind: StreamEventStats(*values) for kind, values in totals.items()}

    def snapshot_wait_edges(self) -> tuple[WaitEdgeRecord, ...]:
        return tuple(
            edge
            for tracker in self._event_trackers()
            for edge in tracker.snapshot_wait_edges()
        )

    def _run_drop_tensor(self, tensor_ids: list[tuple[int, int]]) -> None:
        """Free storage for the given tensor IDs at the specified microbatch index."""
        with self.stream_manager.compute_stream:
            for tensor_id, micro_batch_idx in tensor_ids:
                ti = self.instance_objects_info.tensor_instances.get(
                    (tensor_id, micro_batch_idx)
                )
                if (
                    ti is not None
                    and ti.tensor is not None
                    and not ti.is_empty
                    and ti.tensor_meta.source not in (SourceType.PARAM, SourceType.GRAD)
                ):
                    drop = ti.tensor_meta.source != SourceType.FWD_OUTPUT
                    ti.free_storage(drop=drop)

    def get_losses(self) -> list[torch.Tensor]:
        if self.n_microbatches is None:
            raise RuntimeError("ScheduleRunner has no microbatch count")
        if self.loss_tensor_id is None:
            raise RuntimeError(
                "ScheduleRunner has no loss identity; regenerate meta info"
            )
        losses = [
            self._losses[i] for i in range(self.n_microbatches) if i in self._losses
        ]
        with self.stream_manager.compute_stream:
            if self.group is not None:
                src_rank = self.loss_rank
                loss_values = torch.empty(
                    self.n_microbatches, device=self.device, dtype=torch.float32
                )
                if get_rank(self.group) == src_rank:
                    if len(losses) != self.n_microbatches:
                        raise RuntimeError(
                            "The loss-producing pipeline rank did not produce every microbatch loss"
                        )
                    loss_values.copy_(torch.stack(losses))
                dist.broadcast(loss_values, group_src=src_rank, group=self.group)
                losses = list(loss_values.unbind())
            elif len(losses) != self.n_microbatches:
                raise RuntimeError("The pipeline did not produce every microbatch loss")
        self.stream_manager.synchronize_all()
        return losses

    def print_step_info(
        self, task: ScheduleTask, step_i: int, file: TextIO | None = None
    ) -> None:
        stage_type = task.type if hasattr(task, "type") else task["type"]
        append_str = ""
        if isinstance(task, P2PTask):
            if stage_type in (StageType.SEND, StageType.YCCL_SEND):
                append_str = f" Sending to rank {task.peer_rank}"
            elif stage_type in (StageType.RECV, StageType.YCCL_RECV):
                append_str = f" Receiving from rank {task.peer_rank}"
        if isinstance(task, ModelStageTask) and stage_type == StageType.FORWARD:
            stage = self.stages[(task.stage_id, stage_type, task.micro_batch_idx)]
            assert isinstance(stage, _ModelStageInstanceBase)
            assert stage.fn is not None
            append_str = f" {stage.fn.__name__}"
        if isinstance(task, FSDPTask):
            append_str = f" task.fsdp_group_id={task.fsdp_group_id}"
        print(
            f"Running step #{step_i}, {stage_type.name}, at rank {get_rank(self.group)} {append_str}",
            file=file if file is not None else None,
            flush=True,
        )

    def set_kwargs(
        self,
        kwargs: Sequence[dict[str, Any]] | None,
        *,
        flat_by_mbs: list[dict[str, Any]] | None = None,
    ) -> set[int]:
        if kwargs is None:
            return set()
        if flat_by_mbs is None:
            flat_by_mbs = [dict(flatten_named_leaves(inputs)) for inputs in kwargs]
        elif len(flat_by_mbs) != len(kwargs):
            raise ValueError(
                "flat_by_mbs and kwargs must contain the same number of microbatches"
            )
        bindings = getattr(self, "_kwargs_bindings", None)
        if bindings is None:
            bindings = self._build_kwargs_bindings()
            self._kwargs_bindings = bindings
        stored_instance_ids = set()
        for instance, micro_batch_idx, source_key in bindings:
            if source_key in flat_by_mbs[micro_batch_idx]:
                instance.store(
                    flat_by_mbs[micro_batch_idx][source_key],
                    validate_shape=False,
                )
                stored_instance_ids.add(id(instance))
        return stored_instance_ids

    def set_scale_factor(
        self, masked_loss_scale_factors: Sequence[float | torch.Tensor] | None = None
    ) -> None:
        for key, stage_context in self.stage_contexts.items():
            stage_id, micro_batch_idx = key
            if (stage_id, StageType.FORWARD, micro_batch_idx) not in self.stages:
                continue
            stage = self.stages[(stage_id, StageType.FORWARD, micro_batch_idx)]
            if not hasattr(stage, "output_dict"):
                continue
            outputs = stage.output_dict.get(SourceType.FWD_OUTPUT, [])
            stage_context.masked_loss_scale_factor = None
            stage_context.loss_output_index = None
            for index, output in enumerate(outputs):
                if (
                    isinstance(output, TensorInstance)
                    and output.id == self.loss_tensor_id
                ):
                    if masked_loss_scale_factors is None:
                        raise ValueError("Masked loss scale factors are required")
                    stage_context.loss_output_index = index
                    stage_context.masked_loss_scale_factor = masked_loss_scale_factors[
                        micro_batch_idx
                    ]

    def set_grads(self) -> None:
        for _, module_instance in self.instance_objects_info.module_instances_items():
            for param_instance in module_instance.param_instances:
                param_instance.set_grads()

    def zero_grad(self) -> None:
        for _, module_instance in self.instance_objects_info.module_instances_items():
            for param_instance in module_instance.param_instances:
                param_instance.zero_grad()

    def drop_raw_grad_references(self) -> None:
        for _, module_instance in self.instance_objects_info.module_instances_items():
            for param_instance in module_instance.param_instances:
                if (
                    param_instance.tensor is not None
                    and param_instance.grad is not None
                    and param_instance.grad.tensor is not None
                    and param_instance.tensor.grad is param_instance.grad.tensor
                ):
                    param_instance.tensor.grad = None

    def finalize_backward(self) -> None:
        if self.fsdp_providers is None:
            return
        for fsdp_provider in self.fsdp_providers.values():
            fsdp_provider.finalize_backward()

    def _release_iteration_state(self) -> None:
        for context in self.stage_contexts.values():
            context.graph = None
            context.rng_state = None
            context.gradw_funcs = []
            context.gradw_specs = []

        for tensor_instance in self.instance_objects_info.tensor_instances.values():
            tensor_meta = tensor_instance.tensor_meta
            if (
                tensor_instance.tensor is not None
                and tensor_meta.is_floating_point
                and not tensor_meta.is_input
                and tensor_meta.source not in (SourceType.PARAM, SourceType.GRAD)
            ):
                tensor_instance.free_storage(drop=True)

    def _finish_iteration(
        self, *, attach_gradients: bool
    ) -> tuple[list[torch.Tensor], torch.Tensor | None]:
        assert self.dynamic_shape_manager is not None
        with self.stream_manager.compute_stream:
            self.dynamic_shape_manager.finish_iteration()
            self.finalize_backward()
            if attach_gradients:
                self.set_grads()
            losses = self.get_losses()
            grad_norm = (
                self._optimizer_stage.grad_norm
                if self._optimizer_stage is not None
                else None
            )
            self._release_iteration_state()
            self._losses.clear()
        return losses, grad_norm

    def run_schedule(
        self,
        /,
        *,
        batches: Sequence[object],
        masked_loss_scale_factors: Sequence[float | torch.Tensor] | None = None,
        loss_scale_factors: Sequence[float | torch.Tensor] | None = None,
        zero_grad: bool = True,
        verbose: bool = False,
        step_context: Callable[[], AbstractContextManager[Any]] | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor | None]:
        if self.dynamic_shape_manager is None:
            raise RuntimeError("ScheduleRunner has no dynamic shape manager")
        if self._failed:
            raise RuntimeError(
                "ScheduleRunner cannot be reused after schedule execution failed"
            )
        if self._optimizer_stage is not None and not self._optimizer_stage.optimizers:
            raise RuntimeError("PP optimizer stage is not bound")
        self._losses.clear()
        if self._optimizer_stage is not None:
            self._optimizer_stage.grad_norm = None
        try:
            kwargs = [_batch_fields(batch) for batch in batches]
            if loss_scale_factors is not None:
                for i in range(len(batches)):
                    kwargs[i]["loss_scale_factor"] = loss_scale_factors[i]
            if zero_grad:
                self.zero_grad()
            else:
                self.drop_raw_grad_references()

            flat_by_mbs = [dict(flatten_named_leaves(inputs)) for inputs in kwargs]
            kwargs_instance_ids = self.set_kwargs(kwargs, flat_by_mbs=flat_by_mbs)
            self.set_scale_factor(masked_loss_scale_factors)
            self.dynamic_shape_manager.reset_dynamic_groups_state()
            # Shape consumers post exact Gloo routes before GPU execution;
            # producers send lazily when they learn the runtime shape.
            self.dynamic_shape_manager.post_receives()
            self.init_inputs(
                batches,
                extra_inputs=kwargs,
                flat_by_mbs=flat_by_mbs,
                skip_instance_ids=kwargs_instance_ids,
            )

            # Keep backward work on the scheduling thread, including gradient accumulation.
            with (
                torch.autograd.set_multithreading_enabled(False),
                contextlib.ExitStack() as contexts,
            ):
                contexts.enter_context((step_context or contextlib.nullcontext)())
                in_optimizer_context = False
                for i, task in enumerate(self.schedule):
                    is_optimizer = isinstance(task, OptimizerStepTask)
                    if is_optimizer != in_optimizer_context:
                        contexts.close()
                        context_factory = None if is_optimizer else step_context
                        contexts.enter_context(
                            (context_factory or contextlib.nullcontext)()
                        )
                        in_optimizer_context = is_optimizer
                    if verbose:
                        self.print_step_info(task, i)
                    self.run_stage(task, i)
            return self._finish_iteration(attach_gradients=not self.has_optimizer_stage)
        except BaseException:
            self._losses.clear()
            self._failed = True
            self.dynamic_shape_manager.abort_iteration()
            raise
