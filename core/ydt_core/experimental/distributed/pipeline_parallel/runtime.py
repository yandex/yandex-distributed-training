from __future__ import annotations

import contextlib
from enum import Enum, auto
from typing import TYPE_CHECKING, Any

import torch

from .meta_run.stage_controller import StageController

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from contextlib import AbstractContextManager

    from ydt_core.data.batch import Batch
    from ydt_core.distributed.parallel_dims import ParallelDims
    from ydt_core.experimental.nn.models.pp_model import PPModel
    from ydt_core.lr_scheduler import LambdaLRGroup

    from .meta_run.meta_object_manager import PPMetaObjectsInfo
    from .schedule_builders import PPRankPlan, Schedule
    from .schedule_runner.schedule_runner import ScheduleRunner
    from .tensor_ops import TensorOperations


class _PPInitializerState(Enum):
    CREATED = auto()
    MODEL_BUILT = auto()
    FINALIZED = auto()
    FAILED = auto()


class PPExecution:
    """Trainer-facing facade for pipeline-parallel training execution."""

    def __init__(self, runner: ScheduleRunner, *, debug_mode: bool = False) -> None:
        self._runner = runner
        self._closed = False
        self._debug_mode = debug_mode
        self._lr_scheduler: LambdaLRGroup | None = None
        self._optimizer_step: Callable[[], torch.Tensor] | None = None
        self._gradient_accumulation_steps = 1
        self._optimizer_context: Callable[[], AbstractContextManager[Any]] | None = None

    def set_profiling_state(self, profiler: torch.profiler.profile | None) -> None:
        active = profiler is not None and profiler.current_action in (
            torch.profiler.ProfilerAction.RECORD,
            torch.profiler.ProfilerAction.RECORD_AND_SAVE,
        )
        self._runner.set_debug_mode(self._debug_mode and active)

    @property
    def has_optimizer_stage(self) -> bool:
        return self._runner.has_optimizer_stage

    def forward_backward(
        self,
        *,
        batches: Sequence[Batch],
        masked_loss_scale_factors: Sequence[torch.Tensor],
        loss_scale_factors: Sequence[torch.Tensor],
        zero_grad: bool = True,
    ) -> tuple[list[torch.Tensor], torch.Tensor | None]:
        if self._closed:
            raise RuntimeError("PPExecution is closed")
        return self._runner.run_schedule(
            batches=batches,
            masked_loss_scale_factors=masked_loss_scale_factors,
            loss_scale_factors=loss_scale_factors,
            zero_grad=zero_grad,
            verbose=False,
        )

    def forward_backward_step(
        self,
        *,
        batches: Sequence[Batch],
        masked_loss_scale_factors: Sequence[torch.Tensor],
        loss_scale_factors: Sequence[torch.Tensor],
        gradient_accumulation_steps: int,
        step_context: Callable[[], AbstractContextManager[Any]] | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor | None]:
        if self._closed:
            raise RuntimeError("PPExecution is closed")
        if (
            type(gradient_accumulation_steps) is not int
            or gradient_accumulation_steps < 1
        ):
            raise ValueError("gradient_accumulation_steps must be a positive integer")
        if self.has_optimizer_stage and gradient_accumulation_steps > 1:
            raise ValueError(
                "A scheduled optimizer does not support gradient_accumulation_steps > 1"
            )
        n_microbatches = self._runner.n_microbatches
        assert n_microbatches is not None
        expected_batch_count = gradient_accumulation_steps * n_microbatches
        if not (
            len(batches)
            == len(masked_loss_scale_factors)
            == len(loss_scale_factors)
            == expected_batch_count
        ):
            raise ValueError(
                "PP optimizer step requires matching batch and scale-factor counts "
                f"equal to gradient_accumulation_steps * n_microbatches "
                f"({expected_batch_count}), got {len(batches)}, "
                f"{len(masked_loss_scale_factors)}, and {len(loss_scale_factors)}"
            )

        losses = []
        grad_norm = None
        for accumulation_step in range(gradient_accumulation_steps):
            begin = accumulation_step * n_microbatches
            end = begin + n_microbatches
            batch_losses, grad_norm = self._runner.run_schedule(
                batches=batches[begin:end],
                masked_loss_scale_factors=masked_loss_scale_factors[begin:end],
                loss_scale_factors=loss_scale_factors[begin:end],
                zero_grad=accumulation_step == 0,
                verbose=False,
                step_context=step_context,
            )
            losses.extend(batch_losses)
        return losses, grad_norm

    def train_step(
        self,
        *,
        batches: Sequence[Batch],
        masked_loss_scale_factors: Sequence[torch.Tensor],
        loss_scale_factors: Sequence[torch.Tensor],
        step_context: Callable[[], AbstractContextManager[Any]] | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        if self._closed:
            raise RuntimeError("PPExecution is closed")
        if self._lr_scheduler is None:
            raise RuntimeError("PP optimizer is not bound")
        losses, grad_norm = self.forward_backward_step(
            batches=batches,
            masked_loss_scale_factors=masked_loss_scale_factors,
            loss_scale_factors=loss_scale_factors,
            gradient_accumulation_steps=self._gradient_accumulation_steps,
            step_context=step_context,
        )
        if not self.has_optimizer_stage:
            assert self._optimizer_step is not None
            with (self._optimizer_context or contextlib.nullcontext)():
                grad_norm = self._optimizer_step()
                self.zero_grad()
                self._lr_scheduler.step()
        assert grad_norm is not None
        return losses, grad_norm

    def bind_optimizer(
        self,
        *,
        optimizers: Sequence[torch.optim.Optimizer],
        lr_scheduler: LambdaLRGroup,
        max_grad_norm: float,
        wait_for_checkpoint_staging: Callable[[], None],
        optimizer_step: Callable[[], torch.Tensor] | None = None,
        gradient_accumulation_steps: int = 1,
        optimizer_context: Callable[[], AbstractContextManager[Any]] | None = None,
    ) -> None:
        if self._closed:
            raise RuntimeError("PPExecution is closed")
        if self._lr_scheduler is not None:
            raise RuntimeError("PP optimizer is already bound")
        if not self.has_optimizer_stage and optimizer_step is None:
            raise ValueError(
                "PP training without an optimizer task requires optimizer_step"
            )
        if self.has_optimizer_stage:
            self._runner.bind_optimizer_stage(
                optimizers=optimizers,
                lr_scheduler=lr_scheduler,
                max_grad_norm=max_grad_norm,
                wait_for_checkpoint_staging=wait_for_checkpoint_staging,
                optimizer_context=optimizer_context,
            )
        self._optimizer_step = optimizer_step
        self._gradient_accumulation_steps = gradient_accumulation_steps
        self._optimizer_context = optimizer_context
        self._lr_scheduler = lr_scheduler

    def zero_grad(self) -> None:
        if self._closed:
            raise RuntimeError("PPExecution is closed")
        self._runner.zero_grad()

    def close(self) -> None:
        # ScheduleRunner currently owns no explicit closeable resources. Keep
        # this idempotent boundary for future stream/executor-owned resources.
        self._closed = True


class PPInitializer:
    """Build a PP model and finalize its execution runtime in two phases."""

    def __init__(
        self,
        *,
        trainer_config: Any,
        parallel_dims: ParallelDims,
        device: torch.device,
        tensor_operations: TensorOperations | None = None,
    ) -> None:
        parallelism = trainer_config.optimizations.parallelism
        if parallelism is None or parallelism.experimental_pp is None:
            raise ValueError("PPInitializer requires experimental_pp configuration")
        if tensor_operations is None:
            from ydt_core.experimental.distributed.pp_tensor_ops import (  # noqa: PLC0415
                build_ydt_tensor_operations,
            )

            tensor_operations = build_ydt_tensor_operations()
        self._tensor_operations = tensor_operations
        self._trainer_config = trainer_config
        self._pp_config = parallelism.experimental_pp
        self._parallel_dims = parallel_dims
        self._device = device
        self._entry_controller_mode = StageController().get_mode()
        self._state = _PPInitializerState.CREATED
        self._meta_object_info: PPMetaObjectsInfo | None = None
        self._schedule: Schedule | None = None
        self._rank_plan: PPRankPlan | None = None
        self._model: PPModel | None = None

    def build_model(self) -> PPModel:
        if self._state is not _PPInitializerState.CREATED:
            raise RuntimeError(
                "PPInitializer.build_model() requires CREATED state, "
                f"got {self._state.name}"
            )
        try:
            # Import lazily to keep the package's trainer-facing facade from
            # introducing import cycles with the existing orchestration helpers.
            from ydt_core.experimental.distributed.pipeline_parallel import (  # noqa: PLC0415
                get_param_dtype,
                get_pp_local_rank,
            )
            from ydt_core.experimental.distributed.pp_artifacts import (  # noqa: PLC0415
                build_pp_schedule,
            )
            from ydt_core.experimental.distributed.pp_meta_run import (  # noqa: PLC0415
                meta_run,
            )
            from ydt_core.experimental.nn.models.pp_model import (  # noqa: PLC0415
                PPModel,
            )

            self._meta_object_info = meta_run(
                self._trainer_config,
                self._pp_config,
                self._device.type,
                profiling_config=self._pp_config.profiling,
                tensor_operations=self._tensor_operations,
            )
            self._schedule = build_pp_schedule(
                self._pp_config,
                self._meta_object_info,
                self._parallel_dims,
                yt_config=self._trainer_config.yt_config,
                fsdp_enabled=self._trainer_config.optimizations.parallelism.fsdp
                is not None,
            )
            local_rank = get_pp_local_rank(self._parallel_dims)
            self._rank_plan = self._schedule.rank_plan(local_rank)
            with torch.device("meta"):
                self._model = PPModel(
                    config=self._trainer_config.model,
                    meta_object_info=self._meta_object_info,
                    rank_plan=self._rank_plan,
                    device=self._device,
                    param_dtype=get_param_dtype(self._trainer_config.optimizations),
                )
        except BaseException:
            self._state = _PPInitializerState.FAILED
            StageController().set_mode(self._entry_controller_mode)
            raise
        self._state = _PPInitializerState.MODEL_BUILT
        return self._model

    def finalize(self, model: torch.nn.Module) -> PPExecution:
        if self._state is not _PPInitializerState.MODEL_BUILT:
            raise RuntimeError(
                "PPInitializer.finalize() requires MODEL_BUILT state, "
                f"got {self._state.name}"
            )
        if model is not self._model:
            raise ValueError(
                "PPInitializer.finalize() must receive the model returned by "
                "build_model()"
            )
        assert self._model is not None
        assert self._meta_object_info is not None
        assert self._schedule is not None
        assert self._rank_plan is not None
        try:
            from ydt_core.experimental.distributed.pipeline_parallel import (  # noqa: PLC0415
                build_schedule_runner,
            )

            runner = build_schedule_runner(
                tensor_operations=self._tensor_operations,
                model=self._model,
                meta_object_info=self._meta_object_info,
                schedule=self._schedule,
                rank_plan=self._rank_plan,
                parallel_dims=self._parallel_dims,
                device=self._device,
                debug_mode=False,
                p2p_process_group_strategy=self._pp_config.runtime.p2p_process_group_strategy,
                p2p_nccl_max_ctas=self._pp_config.runtime.p2p_nccl_max_ctas,
            )
        except BaseException:
            self._state = _PPInitializerState.FAILED
            StageController().set_mode(self._entry_controller_mode)
            raise

        self._state = _PPInitializerState.FINALIZED
        self._meta_object_info = None
        self._schedule = None
        self._rank_plan = None
        self._model = None
        return PPExecution(runner, debug_mode=self._pp_config.debug_mode)
