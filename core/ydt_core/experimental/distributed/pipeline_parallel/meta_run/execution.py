from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, fields, replace
from types import TracebackType
from typing import Any

import torch

from ydt_core.experimental.distributed.pipeline_parallel.common import StageType
from ydt_core.experimental.distributed.pipeline_parallel.tensor_ops import (
    TensorOperations,
)

from .materialization import AnalysisState
from .meta_object_manager import PPMetaObjectsInfo
from .pp_meta_io import propagate_dynamic_groups
from .profiling import ProfilingKind
from .profiling.manager import compute_module_config_hash
from .profiling.types import Metric, StageStatistics
from .stage_controller import StageController


@dataclass(frozen=True)
class _ProfilingPass:
    kind: ProfilingKind
    warmup_iterations: int
    measured_iterations: int

    def __post_init__(self) -> None:
        if self.warmup_iterations < 0 or self.measured_iterations < 1:
            raise ValueError(
                "Profiling needs nonnegative warmup and positive iterations"
            )


def _merge_stats_into(existing: StageStatistics, new_stats: StageStatistics) -> None:
    # Preserve the existing convention: zero means this pass did not measure it.
    for field in fields(new_stats):
        value = getattr(new_stats, field.name)
        if isinstance(value, Metric):
            if value.mean != 0.0 or value.std != 0.0:
                setattr(existing, field.name, value)
        elif isinstance(value, (int, float)) and value != 0:
            setattr(existing, field.name, value)


class _MetaRunSession:
    """Own one disposable model's construction, gathering and profiling lifecycle."""

    def __init__(
        self,
        *,
        device: torch.device,
        tensor_operations: TensorOperations,
        enable_grad_w: bool = False,
        local_world_size: int | None = None,
        parallelism: dict[str, Any] | None = None,
    ) -> None:
        self.controller = StageController()
        self.device = device
        self._operations = tensor_operations
        self._enable_grad_w = enable_grad_w
        self._local_world_size = local_world_size
        self._parallelism = parallelism
        self._stack = ExitStack()
        self._state = "new"
        self._model: torch.nn.Module | None = None
        self._metadata: PPMetaObjectsInfo | None = None

    def __enter__(self) -> "_MetaRunSession":
        if self._state != "new":
            raise RuntimeError("Meta-run session cannot be reused")
        try:
            self._stack.enter_context(
                self.controller.analysis_context(self._operations)
            )
            self._stack.callback(self.controller.set_mode, self.controller.get_mode())
            self._stack.callback(
                torch.autograd.grad_mode.set_multithreading_enabled,
                torch.autograd.is_multithreading_enabled(),
            )
            self.controller.hard_reset()
            torch.autograd.grad_mode.set_multithreading_enabled(False)
            self.controller.set_device(self.device)
            self.controller.set_enable_gradw(self._enable_grad_w)
            self.controller.meta_object_manager.local_world_size = (
                self._local_world_size
            )
            self.controller.meta_object_manager.parallelism = self._parallelism
            self._state = "active"
            return self
        except BaseException:
            self._stack.close()
            self._state = "closed"
            raise

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            self.controller.profiler_manager.clear_profilers()
        except BaseException as cleanup_error:
            if exc is None:
                raise
            exc.add_note(f"Analysis cleanup failed: {cleanup_error}")
        finally:
            self._state = "closed"
            self._model = None
            self._metadata = None
            self._stack.__exit__(exc_type, exc, traceback)

    @property
    def analysis_state(self) -> AnalysisState:
        state = self.controller.analysis_state
        if state is None or self._state not in {
            "active",
            "initializing",
            "ready",
            "running",
        }:
            raise RuntimeError("Meta-run session is not active")
        return state

    @contextmanager
    def initialization(self) -> Iterator[None]:
        if self._state != "active":
            raise RuntimeError("Meta-run initialization must run exactly once")
        self._state = "initializing"
        with self.controller.gather_meta_context():
            yield
        if self._model is None:
            raise RuntimeError("Meta-run initialization must register a model")
        self._state = "ready"

    def register_model(self, model: torch.nn.Module) -> None:
        if self._state != "initializing" or self._model is not None:
            raise RuntimeError("Register one model during meta-run initialization")
        self.controller.register_model_params(model)
        self.analysis_state.track_tensor_aliases(model)
        self._model = model

    def run(
        self,
        forward_backward: Callable[[], torch.Tensor],
        inputs: dict[str, Any],
        passes: Sequence[_ProfilingPass] = (),
    ) -> PPMetaObjectsInfo:
        if self._state != "ready":
            raise RuntimeError(
                "Meta-run requires completed initialization and runs once"
            )
        self._state = "running"
        self.controller.register_batch_inputs(inputs)
        with self._iteration(None, first=True, last=True, measured=False, iterations=1):
            loss = forward_backward()
            if (
                not isinstance(loss, torch.Tensor)
                or loss.ndim != 0
                or not loss.requires_grad
            ):
                raise ValueError(
                    "forward_backward must return the original scalar loss tensor"
                )
            loss_id = self.controller.meta_object_manager.get_tensor_metadata(loss).id
        assert self._metadata is not None
        self._metadata = replace(self._metadata, loss_tensor_id=loss_id)
        self._metadata.get_loss_tensor_meta()
        for profile_pass in passes:
            for measured, iterations in (
                (False, profile_pass.warmup_iterations),
                (True, profile_pass.measured_iterations),
            ):
                for index in range(iterations):
                    with self._iteration(
                        profile_pass.kind,
                        first=index == 0,
                        last=index + 1 == iterations,
                        measured=measured,
                        iterations=iterations,
                    ):
                        forward_backward()
        assert self._metadata is not None
        propagate_dynamic_groups(self._metadata)
        self._state = "finished"
        return self._metadata

    @contextmanager
    def _iteration(
        self,
        kind: ProfilingKind | None,
        *,
        first: bool,
        last: bool,
        measured: bool,
        iterations: int,
    ) -> Iterator[None]:
        try:
            self._before_forward(kind, first, measured, iterations)
            context = (
                self.controller.gather_meta_context()
                if kind is None
                else self.controller.profile_context()
            )
            with context:
                yield
            # profile_context completes one successful iteration before attachment.
            self._after_backward(kind, last and measured)
        except BaseException as error:
            self._abort_iteration(error)
            raise

    def _before_forward(
        self, kind: ProfilingKind | None, first: bool, measured: bool, iterations: int
    ) -> None:
        self.analysis_state.refresh_buffers()
        if kind is not None and first:
            self.controller.begin_profile_pass(
                kind, total_iterations=iterations, dump_artifacts=measured
            )

    def _after_backward(self, kind: ProfilingKind | None, commit: bool) -> None:
        if kind is None:
            assert self._model is not None
            self.controller.populate_prefixes(self._model)
            self._metadata = self.controller.get_meta_objects_info()
        elif commit:
            self._commit_profile(kind)

    def _abort_iteration(self, error: BaseException) -> None:
        self._state = "failed"
        try:
            self.controller.profiler_manager.clear_profilers()
        except BaseException as cleanup_error:
            error.add_note(f"Analysis cleanup failed: {cleanup_error}")

    def _commit_profile(self, kind: ProfilingKind) -> None:
        assert self._metadata is not None
        profiler = self.controller.profiler_manager
        averages = profiler.get_pass_averages()
        records = (
            profiler.get_allocation_records() if kind is ProfilingKind.MEMORY else {}
        )
        for (_, stage_type), stage in self._metadata.pp_stages_meta.items():
            if stage.fn is None:
                continue
            module = self._metadata.modules_meta.get(stage.module_id)
            config_hash = (
                compute_module_config_hash(module) if module is not None else ""
            )
            key = (str(stage.fn), stage_type, config_hash)
            stats = averages.get(key)
            if stats is None and stage_type is StageType.FORWARD:
                stats = averages.get((key[0], StageType.FORWARD_NO_GRAD, config_hash))
            if stats is not None:
                if stage.stage_statistics is None:
                    stage.stage_statistics = stats
                else:
                    _merge_stats_into(stage.stage_statistics, stats)
            if key in records:
                stage.allocation_records = records[key]
