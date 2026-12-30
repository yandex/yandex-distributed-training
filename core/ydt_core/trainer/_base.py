# adopted from https://github.com/pytorch/torchtitan/blob/main/torchtitan/train.py
import contextlib
import copy
import logging
import os
import pathlib
import sys
import time
from collections.abc import Callable, Generator, Sequence
from dataclasses import replace
from datetime import timedelta
from functools import partial
from typing import Any, Generic, Protocol, TypeVar, cast

import attrs
import cattrs
import torch
import torch._inductor.config
import tyro
import yaml
from beartype import beartype
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.elastic.multiprocessing.errors import record
from torch.profiler import profile

from ydt_core.checkpoint import (
    CheckpointManagerConfigBase,
    CheckpointManagerProtocol,
    OptionalCheckpointManagerConfig,
)
from ydt_core.cli.entrypoint import ConfigOfCallable
from ydt_core.compile import CompileConfig, CompiledModuleBase
from ydt_core.data.batch import Batch, BatchIterableConfigBase
from ydt_core.device import device_type
from ydt_core.distributed.clip_grad import clip_grad_norm_
from ydt_core.distributed.fake_fsdp import FakeFSDPConfig
from ydt_core.distributed.init import (
    CommConfig,
    configure_determinism,
    init_distributed,
)
from ydt_core.distributed.parallel_dims import ParallelDims
from ydt_core.experimental.distributed.pipeline_parallel import (
    PPExecution,
    PPInitializer,
)
from ydt_core.experimental.optim.optimizers2d.muon.config import MuonConfig
from ydt_core.experimental.sonic_moe import SonicMoEConfig
from ydt_core.fp8.fsdp_utils import precompute_float8_dynamic_scale_for_ya_fsdp
from ydt_core.gc import GarbageCollectorConfig
from ydt_core.jaxtyping import jaxtyped
from ydt_core.logging.metrics import MetricsProcessorConfig
from ydt_core.logging.metrics.color import color
from ydt_core.logging.metrics.loggers.tensorboard import TensorBoardLoggerConfig
from ydt_core.logging.metrics.memory import (
    build_device_memory_monitor,
    get_peak_flops,
    get_precision_peak_flops,
)
from ydt_core.logging.metrics.metric import Metric, ReduceOp
from ydt_core.logging.metrics.mfu import (
    TrainingFlopsCounter,
    equivalent_peak_flops,
)
from ydt_core.logging.metrics.timers import TimerRecord, Timers, TimerType
from ydt_core.lr_scheduler import (
    LinearWarmupStableDecayLRSchedulerConfig,
    LRSchedulerConfig,
)
from ydt_core.model import TrainModelBase
from ydt_core.nn.flops import ComputeDtype, FlopCount, FlopPrecision
from ydt_core.nn.modules import (
    ModuleConfigBase,
    register_optimizer_step_post_hooks,
    replace_if_missing,
)
from ydt_core.nn.modules.residual.attention import AttentionResidualConfig
from ydt_core.nn.modules.residual.gated import GatedResidualConfig
from ydt_core.nn.modules.residual.single_pass_mhc._common import MHCConfigBase
from ydt_core.optim import OptimizerConfigRegistry, PairedOptimizerConfig
from ydt_core.optimizations import OptimizationsConfig
from ydt_core.preemption import (
    NoopPreemptionHandler,
    PreemptionHandler,
    build_preemption_handler,
)
from ydt_core.profiling.memory_snapshot import (
    MEMORY_SNAPSHOT_MAX_ENTRIES,
    MemoryProfiler,
    MemorySnapshotConfig,
)
from ydt_core.profiling.profiling import ProfilingConfig
from ydt_core.telemetry import (
    Event,
    EventLogger,
    NoopEventLogger,
    OptionalEventLoggerConfig,
    event_logger_registry,
)
from ydt_core.validators import Validator, ValidatorConfigBase
from ydt_core.yt import YTConfig, YTPath

logger = logging.getLogger(__name__)

TrainerT_co = TypeVar("TrainerT_co", bound="TrainerProtocol", covariant=True)


class TrainerConfigProtocol(ConfigOfCallable[bool], Protocol, Generic[TrainerT_co]):  # noqa: UP046
    def build_trainer(self) -> TrainerT_co: ...

    def build_callable(self) -> Callable[[], bool]:
        return self.build_trainer().run


class TrainerProtocol(Stateful, Protocol):
    preemption_handler: PreemptionHandler

    def train(self) -> bool:
        """Run training. Returns whether the run was interrupted before finishing."""
        ...

    def __call__(self) -> bool:
        return self.train()

    def close(self) -> None: ...

    def run(self) -> bool:
        """Run training and acknowledge preemption only after uploads have drained."""
        interrupted = self.train()
        self.close()
        if interrupted:
            self.preemption_handler.request_restart()
        return interrupted


def _config_uses_unsupported_residuals(config: object) -> bool:
    if isinstance(
        config, (AttentionResidualConfig, GatedResidualConfig, MHCConfigBase)
    ):
        return True
    if not attrs.has(type(config)):
        return False
    config_type = cast("type[attrs.AttrsInstance]", type(config))
    return any(
        _config_uses_unsupported_residuals(getattr(config, field.name))
        for field in attrs.fields(config_type)
    )


def fill_num_steps_to_run(
    num_steps_to_run: int, self: "TrainingConfigBase[Batch]"
) -> int:
    return (
        num_steps_to_run
        if num_steps_to_run is not tyro.MISSING or self.num_steps is tyro.MISSING
        else self.num_steps
    )


@attrs.define
class TrainingConfigBase[BatchT: Batch]:
    dataloader: BatchIterableConfigBase[BatchT]
    num_steps: int = tyro.MISSING
    num_steps_to_run: int = attrs.field(
        default=tyro.MISSING,
        converter=attrs.Converter(fill_num_steps_to_run, takes_self=True),  # type: ignore[misc, call-overload]
    )
    """"May be smaller than num_steps in case we want the run to stop before the end of training."""
    gradient_accumulation_steps: int = 1
    optimizer: OptimizerConfigRegistry = tyro.constructors.MISSING_NONPROP
    lr_scheduler: LRSchedulerConfig = attrs.field(
        factory=LinearWarmupStableDecayLRSchedulerConfig
    )
    max_norm: float = 1.0
    """Max norm for gradient clipping."""
    preemption: bool = True
    """Handle scheduler interruption requests when checkpointing is enabled."""

    @num_steps_to_run.validator
    def validate_num_steps_to_run(
        self, attribute: "attrs.Attribute[int]", value: int
    ) -> None:
        if (
            self.num_steps_to_run is not tyro.MISSING
            and self.num_steps is not tyro.MISSING
            and self.num_steps_to_run > self.num_steps
        ):
            raise ValueError(
                f"num_steps_to_run ({self.num_steps_to_run}) must be"
                f" less than or equal to num_steps ({self.num_steps})."
            )


def fill_base_dir_yt_config[T: pathlib.Path | YTPath](
    base_dir: T, self: "TrainerConfigBase[Batch, CompileConfig]"
) -> T:
    if not isinstance(base_dir, YTPath):
        return base_dir
    return cast("T", replace_if_missing(base_dir, yt_config=self.yt_config))


def fill_tensorboard_trace_dir(
    metrics: MetricsProcessorConfig, self: "TrainerConfigBase[Batch, CompileConfig]"
) -> MetricsProcessorConfig:
    if self.base_dir is None:
        return metrics
    return attrs.evolve(
        metrics,
        loggers=[
            replace_if_missing(logger, path=self.base_dir.joinpath("tensor-board"))
            if isinstance(logger, TensorBoardLoggerConfig)
            else logger
            for logger in metrics.loggers
        ],
    )


def fill_metrics_yt_config(
    metrics: MetricsProcessorConfig, self: "TrainerConfigBase[Batch, CompileConfig]"
) -> MetricsProcessorConfig:
    return attrs.evolve(
        metrics,
        loggers=[
            attrs.evolve(
                logger, path=replace_if_missing(logger.path, yt_config=self.yt_config)
            )
            if isinstance(logger, TensorBoardLoggerConfig)
            and isinstance(logger.path, YTPath)
            else logger
            for logger in metrics.loggers
        ],
    )


def fill_checkpoint_checkpoint_dir[
    T: CheckpointManagerConfigBase[CheckpointManagerProtocol]
](checkpoint: T, self: "TrainerConfigBase[Batch, CompileConfig]") -> T:
    if self.base_dir is None:
        return checkpoint
    return replace_if_missing(checkpoint, path=self.base_dir.joinpath("checkpoints"))


def fill_checkpoint_yt_config[
    T: CheckpointManagerConfigBase[CheckpointManagerProtocol]
](checkpoint: T, self: "TrainerConfigBase[Batch, CompileConfig]") -> T:
    return replace_if_missing(checkpoint, yt_config=self.yt_config)


def fill_profiling_path(
    profiling: ProfilingConfig, self: "TrainerConfigBase[Batch, CompileConfig]"
) -> ProfilingConfig:
    if self.base_dir is None:
        return profiling
    return replace_if_missing(profiling, path=self.base_dir.joinpath("traces"))


def fill_profiling_yt_config(
    profiling: ProfilingConfig, self: "TrainerConfigBase[Batch, CompileConfig]"
) -> ProfilingConfig:
    return attrs.evolve(
        profiling,
        path=(
            replace_if_missing(profiling.path, yt_config=self.yt_config)
            if isinstance(profiling.path, YTPath)
            else profiling.path
        ),
    )


def fill_memory_snapshot_path(
    memory_snapshot: MemorySnapshotConfig,
    self: "TrainerConfigBase[Batch, CompileConfig]",
) -> MemorySnapshotConfig:
    if self.base_dir is None:
        return memory_snapshot
    return replace_if_missing(memory_snapshot, path=self.base_dir.joinpath("snapshots"))


def fill_memory_snapshot_yt_config(
    memory_snapshot: MemorySnapshotConfig,
    self: "TrainerConfigBase[Batch, CompileConfig]",
) -> MemorySnapshotConfig:
    return attrs.evolve(
        memory_snapshot,
        path=(
            replace_if_missing(memory_snapshot.path, yt_config=self.yt_config)
            if isinstance(memory_snapshot.path, YTPath)
            else memory_snapshot.path
        ),
    )


@attrs.define(slots=False)
class TrainerConfigBase[BatchT: Batch, CompileConfigT: CompileConfig](
    TrainerConfigProtocol["Trainer[BatchT]"]
):
    yt_config: YTConfig = attrs.field(factory=YTConfig)
    base_dir: pathlib.Path | YTPath | None = attrs.field(
        default=None,
        converter=attrs.Converter(fill_base_dir_yt_config, takes_self=True),  # type: ignore[misc, call-overload]
    )
    """Folder to dump job outputs to."""

    @base_dir.validator
    def validate_base_dir(
        self,
        attribute: "attrs.Attribute[pathlib.Path | YTPath | None]",
        value: pathlib.Path | YTPath | None,
    ) -> None:
        if value is not None and (
            (
                not isinstance(value, YTPath)
                or os.getenv("YDT_DISABLE_YT_PATH_CHECKS") != "1"
            )
            and value.exists()
        ):
            logger.warning(f"Base dir {value} already exists.")

    print_config: bool = True
    save_config: bool = True
    fail_on_config_mismatch: bool = True
    metrics: MetricsProcessorConfig = attrs.field(
        factory=MetricsProcessorConfig,
        converter=attrs.converters.pipe(  # type: ignore[misc]
            attrs.Converter(fill_tensorboard_trace_dir, takes_self=True),  # type: ignore[call-overload]
            attrs.Converter(fill_metrics_yt_config, takes_self=True),  # type: ignore[call-overload]
        ),
    )
    model: ModuleConfigBase[TrainModelBase[BatchT, CompileConfigT], BatchT] = (
        attrs.field(kw_only=True)
    )
    training: TrainingConfigBase[BatchT] = attrs.field(kw_only=True)
    validators: Sequence[ValidatorConfigBase[BatchT]] = attrs.field(factory=list)
    optimizations: OptimizationsConfig[CompileConfigT] = attrs.field(kw_only=True)

    @optimizations.validator
    def validate_optimizations[
        OptimizationsConfigT: OptimizationsConfig[CompileConfig]
    ](
        self,
        attribute: "attrs.Attribute[OptimizationsConfigT]",
        value: OptimizationsConfigT,
    ) -> None:
        optimizer = self.training.optimizer
        if (
            isinstance(value.moe_impl, SonicMoEConfig)
            and isinstance(optimizer, PairedOptimizerConfig)
            and any(
                isinstance(branch, MuonConfig)
                for branch in (optimizer.first, optimizer.second)
            )
        ):
            raise ValueError("sonic-moe does not support the Muon optimizer")
        if (
            value.parallelism is not None
            and value.parallelism.experimental_pp is not None
            and isinstance(self.training.optimizer, PairedOptimizerConfig)
        ):
            raise ValueError("Pipeline parallelism does not support paired optimizers")
        if (
            value.parallelism is not None
            and value.parallelism.experimental_pp is not None
            and _config_uses_unsupported_residuals(self.model)
        ):
            raise ValueError(
                "Experimental pipeline parallelism requires Standard residuals"
            )

    comm: CommConfig = attrs.field(factory=CommConfig)
    checkpoint: OptionalCheckpointManagerConfig = attrs.field(
        default=None,
        converter=attrs.converters.optional(
            attrs.converters.pipe(  # type: ignore[misc]
                attrs.Converter(fill_checkpoint_checkpoint_dir, takes_self=True),  # type: ignore[call-overload]
                attrs.Converter(fill_checkpoint_yt_config, takes_self=True),  # type: ignore[call-overload]
            )
        ),
    )

    gc: GarbageCollectorConfig = attrs.field(factory=GarbageCollectorConfig)
    profiling: ProfilingConfig | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(
            attrs.converters.pipe(  # type: ignore[misc]
                attrs.Converter(fill_profiling_path, takes_self=True),  # type: ignore[call-overload]
                attrs.Converter(fill_profiling_yt_config, takes_self=True),  # type: ignore[call-overload]
            )
        ),
    )
    memory_snapshot: MemorySnapshotConfig | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(
            attrs.converters.pipe(  # type: ignore[misc]
                attrs.Converter(fill_memory_snapshot_path, takes_self=True),  # type: ignore[call-overload]
                attrs.Converter(fill_memory_snapshot_yt_config, takes_self=True),  # type: ignore[call-overload]
            )
        ),
    )
    event_logger: OptionalEventLoggerConfig = attrs.field(
        factory=event_logger_registry.build_default
    )
    seed: int = 42
    """The base RNG seed used for training."""
    deterministic: bool = False
    """Whether to use deterministic algorithms wherever possible, may be slower."""
    cuda_sync_timers: bool = True

    def __attrs_post_init__(self) -> None:
        self.validate_fake_fsdp()

    def validate_fake_fsdp(self) -> None:
        parallelism = self.optimizations.parallelism
        if parallelism is None or not isinstance(parallelism.fsdp, FakeFSDPConfig):
            return
        if self.checkpoint is not None:
            raise ValueError(
                "FakeFSDP does not support checkpoint loading or saving; "
                "set checkpoint=null for synthetic training runs."
            )
        optimizer = self.training.optimizer
        optimizers = (
            (optimizer.first, optimizer.second)
            if isinstance(optimizer, PairedOptimizerConfig)
            else (optimizer,)
        )
        if any(isinstance(config, MuonConfig) for config in optimizers):
            raise ValueError("FakeFSDP does not support Muon; use AdamW instead.")

    @property
    def num_batches_per_train_step(self) -> int:
        return self.training.gradient_accumulation_steps * (
            pp_config.n_microbatches
            if (
                (parallelism_config := self.optimizations.parallelism) is not None
                and (pp_config := parallelism_config.experimental_pp) is not None
            )
            else 1
        )

    def build_trainer(self) -> "Trainer[BatchT]":
        return cast("Trainer[BatchT]", Trainer(self))


class Trainer[BatchT: Batch](TrainerProtocol):
    _training_flops_counter: TrainingFlopsCounter[BatchT] | None = None
    _step_flops: FlopCount | None = None
    parallel_dims: ParallelDims | None
    checkpoint_manager: CheckpointManagerProtocol | None
    _pp_execution: PPExecution | None = None

    # Enable debug tracing on failure: https://pytorch.org/docs/stable/elastic/errors.html
    @record
    def __init__[CompileConfigT: CompileConfig](  # noqa: PLR0912, PLR0915
        self, config: "TrainerConfigBase[BatchT, CompileConfigT]"
    ):
        config.validate_fake_fsdp()
        self.timers = Timers()
        init_timer = self.timers("initialization", timer_type=TimerType.CPU)
        init_timer.start()

        if config.memory_snapshot is not None:
            torch.cuda.memory._record_memory_history(
                max_entries=MEMORY_SNAPSHOT_MAX_ENTRIES
            )

        self.config = config
        config_dict_with_defaults = cattrs.global_converter.copy(
            omit_if_default=False
        ).unstructure(config)

        if config.print_config:
            logger.info(f"Running with args: {cattrs.unstructure(config)}.")

        # init distributed and build meshes
        if (parallelism_config := config.optimizations.parallelism) is not None:
            init_distributed(
                sm_carveout=self.config.comm.sm_carveout,
                deepgemm_sm_carveout=self.config.comm.deepgemm_sm_carveout,
            )
            self.parallel_dims = parallelism_config.build_parallel_dims()
            self.set_pg_timeouts(self.config.comm.init_timeout_seconds)
        else:
            self.parallel_dims = None
        self.preemption_handler = (
            build_preemption_handler()
            if config.training.preemption
            and config.checkpoint is not None
            and config.checkpoint.freq is not None
            else NoopPreemptionHandler()
        )
        if config.base_dir is not None:
            config_path = config.base_dir.joinpath("config.yaml")
            if config.fail_on_config_mismatch and config_path.exists():
                with (
                    config_path.read_to_stream()
                    if isinstance(config_path, YTPath)
                    else open(config_path)
                ) as stream:
                    existing_config = cattrs.structure(
                        yaml.safe_load(stream), type(config)
                    )
                if config != existing_config:
                    raise RuntimeError(
                        "Mismatch between current config and one saved in base_dir."
                        " To ignore set fail_on_config_mismatch to False."
                    )
            config.base_dir.mkdir(parents=True, exist_ok=True)
            if config.save_config:
                if torch.distributed.is_initialized():
                    torch.distributed.barrier()
                if (
                    not torch.distributed.is_initialized()
                    or torch.distributed.get_rank() == 0
                ):
                    with (
                        config_path.write_from_stream("w")
                        if isinstance(config_path, YTPath)
                        else open(config_path, "w")
                    ) as f:
                        f.write(
                            yaml.safe_dump(config_dict_with_defaults, sort_keys=False)
                        )

        begin = time.monotonic()
        logger.info("Building training event logger.")
        self.event_logger: EventLogger = (
            config.event_logger.build_logger()
            if config.event_logger is not None
            else NoopEventLogger()
        )
        logger.info(
            f"Finished building training event logger in {time.monotonic() - begin:.2f} seconds."
        )
        self.event_logger.start(Event.RUN, config=config_dict_with_defaults)

        # take control of garbage collection to avoid stragglers
        self.gc_handler = config.gc.build_gc()

        if (
            self.config.optimizations.compile is not None
            and self.config.optimizations.compile.recompile_limit is not None
        ):
            torch.compiler.config.recompile_limit = (
                self.config.optimizations.compile.recompile_limit
            )

        if (
            self.config.optimizations.compile is not None
            and self.config.optimizations.compile.enable_overlap_scheduling is not None
        ):
            torch._inductor.config.aten_distributed_optimizations.enable_overlap_scheduling = self.config.optimizations.compile.enable_overlap_scheduling

        # Set random seed, and maybe enable deterministic mode
        # (mainly for debugging, expect perf loss).
        configure_determinism(
            seed=config.seed,
            deterministic=config.deterministic,
            parallel_dims=self.parallel_dims,
        )

        # build dataloader
        begin = time.monotonic()
        logger.info("Building dataloader.")
        self.dataloader = config.training.dataloader.build_iterable(
            prefetch_scale_factor=config.num_batches_per_train_step,
            parallel_dims=self.parallel_dims,
        )
        self.data_iterator = iter(self.dataloader)
        logger.info(
            f"Finished building dataloader in {time.monotonic() - begin:.2f} seconds."
        )

        # build model (using meta init)
        begin = time.monotonic()
        logger.info("Building model on meta device.")
        self.event_logger.start(Event.MODEL_CREATION)
        if (parallelism_config := config.optimizations.parallelism) is not None and (
            pp_config := parallelism_config.experimental_pp
        ) is not None:
            assert self.parallel_dims is not None
            pp_initializer = PPInitializer(
                trainer_config=config,
                parallel_dims=self.parallel_dims,
                device=torch.device(device_type),
            )
            self.model = cast(
                "TrainModelBase[BatchT, Any]",
                pp_initializer.build_model(),
            )
        else:
            # build model (using meta init)
            with torch.device("meta"):
                self.model = config.model.build_module()
            logger.info(
                f"Finished building model on meta device"
                f" in {time.monotonic() - begin:.2f} seconds."
            )

            model_param_count = sum(p.numel() for p in self.model.parameters())
            logger.info(
                f"{color.red}Model size: {model_param_count:,} total parameters.{color.reset}"
            )

        # metrics logging
        begin = time.monotonic()
        logger.info("Building metrics processor.")
        self.metrics_processor = config.metrics.build_metrics_processor(
            event_logger=self.event_logger,
            parameters=config_dict_with_defaults,
            reduce_process_group=(
                self.parallel_dims.global_meshes["non_pp"].get_group()
                if self.parallel_dims is not None and self.parallel_dims.pp_enabled
                else None
            ),
        )
        logger.info(
            f"Finished building metrics processor"
            f" in {time.monotonic() - begin:.2f} seconds."
        )
        self.device_memory_monitor = build_device_memory_monitor()

        # apply activation checkpointing, torch.compile, FSDP, CP, freeze parameters
        begin = time.monotonic()
        logger.info("Applying optimizations.")
        config.optimizations.apply(
            self.model, parallel_dims=self.parallel_dims, skip_init=True
        )
        logger.info(
            f"Finished applying optimizations"
            f" in {time.monotonic() - begin:.2f} seconds."
        )

        self.event_logger.start(Event.MODEL_INITIALIZATION)
        begin = time.monotonic()
        logger.info("Initializing the model.")
        self.model.to_empty(device=device_type)
        with torch.no_grad():
            self.model.init_weights()
            if parallelism_config is not None and pp_config is not None:
                self._pp_execution = pp_initializer.finalize(self.model)
            with torch.device(device_type):
                self.model.warm_up_buffers(
                    max_position_idx=(
                        config.training.dataloader.max_sample_size - 1
                        if config.training.dataloader.max_sample_size is not None
                        else None
                    )
                )
        logger.info(
            f"Finished initializing the model"
            f" in {time.monotonic() - begin:.2f} seconds."
        )
        self.event_logger.finish(Event.MODEL_INITIALIZATION)
        self.event_logger.finish(Event.MODEL_CREATION)

        # initialize device memory monitor and get peak flops for MFU calculation
        self._gpu_peak_flops = get_peak_flops(self.device_memory_monitor.device_name)
        self._gpu_precision_peak_flops = get_precision_peak_flops(
            self.device_memory_monitor.device_name, self._gpu_peak_flops
        )
        logger.info(f"Peak FLOPS used for computing MFU: {self._gpu_peak_flops:.3e}.")
        device_mem_stats = self.device_memory_monitor.get_peak_stats()
        logger.info(
            f"{device_type.upper()} memory usage for model: "
            f"{device_mem_stats.max_reserved_gib:.2f}GiB"
            f"({device_mem_stats.max_reserved_pct:.2f}%)."
        )

        # build optimizer(s) after applying parallelisms to the model
        begin = time.monotonic()
        logger.info("Building optimizer(s) and lr scheduler.")
        fsdp_group = (
            self.parallel_dims.meshes["fsdp"].get_group()
            if self.parallel_dims is not None and self.parallel_dims.fsdp_enabled
            else None
        )
        self.optimizers = config.training.optimizer.build_optimizers(
            self.model, process_group=fsdp_group
        )
        # Module post-step hooks: batched all_reduce uses the FSDP process group
        # only (same group as optimizer state sharding), not EP/CP-only groups.
        register_optimizer_step_post_hooks(
            self.optimizers[-1], self.model, process_group=fsdp_group
        )
        self.lr_scheduler = config.training.lr_scheduler.build_lr_scheduler_group(
            self.optimizers, total_steps=config.training.num_steps
        )
        logger.info(
            f"Finished building optimizer(s) and lr scheduler"
            f" in {time.monotonic() - begin:.2f} seconds."
        )

        begin = time.monotonic()
        logger.info("Building validators.")
        self.validators = [
            val_config.build_validator(
                model=self.model,
                gradient_accumulation_steps=config.training.gradient_accumulation_steps,
                parallel_dims=self.parallel_dims,
                metrics_processor=self.metrics_processor,
            )
            for val_config in config.validators
        ]
        logger.info(
            f"Finished building validators in {time.monotonic() - begin:.2f} seconds."
        )

        # Initialize trainer states that will be saved in checkpoint.
        # These attributes must be initialized before checkpoint loading.
        self.num_steps = 0
        self.total_batch_size = 0

        if config.checkpoint is not None:
            begin = time.monotonic()
            logger.info("Building checkpoint manager.")
            self._init_checkpoint_manager()
            assert self.checkpoint_manager is not None
            logger.info(
                f"Finished building checkpoint manager"
                f" in {time.monotonic() - begin:.2f} seconds."
            )
            self.event_logger.start(Event.CHECKPOINT_LOADING)
            begin = time.monotonic()
            logger.info("Loading initial checkpoint.")
            with self.timers("checkpoint_loading", timer_type=TimerType.CPU):
                loaded = self.checkpoint_manager.load()
                if loaded:
                    dl_begin = time.monotonic()
                    logger.info("Building dataloader (after load).")
                    self.data_iterator = iter(self.dataloader)
                    for validator in self.validators:
                        if isinstance(validator, Validator):
                            validator.data_iterator = iter(validator.dataloader)
                    logger.info(
                        f"Finished building dataloader in {time.monotonic() - dl_begin:.2f} seconds (after load)."
                    )
            logger.info(
                f"Finished loading initial checkpoint"
                f" in {time.monotonic() - begin:.2f} seconds."
            )
            self.event_logger.finish(Event.CHECKPOINT_LOADING)
        else:
            self.checkpoint_manager = None

        config.optimizations.init(self.model, parallel_dims=self.parallel_dims)

        if self._pp_execution is not None:
            self._pp_execution.bind_optimizer(
                optimizers=self.optimizers,
                lr_scheduler=self.lr_scheduler,
                max_grad_norm=config.training.max_norm,
                wait_for_checkpoint_staging=(
                    self.checkpoint_manager.wait_for_staging
                    if self.checkpoint_manager is not None
                    else lambda: None
                ),
                optimizer_step=self.optimizer_step,
                gradient_accumulation_steps=config.training.gradient_accumulation_steps,
                optimizer_context=lambda: self.timers(
                    "optimizer", timer_type=TimerType.CUDA
                ),
            )

        self.metrics_processor.start()

        self._init_flops_counters()
        self._train_step_timer = TimerRecord(
            "train_step",
            timer_type=TimerType.CPU if config.cuda_sync_timers else TimerType.CUDA,
            cuda_sync=config.cuda_sync_timers,
        )

        init_timer.end()
        logger.info(
            f"Trainer initialized in {init_timer.total_time():.2f} seconds with "
            f"gradient accumulation steps {config.training.gradient_accumulation_steps}, "
            f"total steps {config.training.num_steps}."
        )

    def _init_checkpoint_manager(self) -> None:
        assert self.config.checkpoint is not None
        self.checkpoint_manager = self.config.checkpoint.build_checkpoint_manager(
            model=self.model,
            optimizations_config=self.config.optimizations,
            optimizers=self.optimizers,
            states={
                "lr_scheduler": self.lr_scheduler,
                "dataloader": self.dataloader,
                "trainer": self,
                **{
                    f"validators.{idx}": validator
                    for idx, validator in enumerate(self.validators)
                },
            },
            node_mesh=(
                self.parallel_dims.global_meshes["node"]
                if self.parallel_dims is not None
                else None
            ),
            world_mesh=(
                self.parallel_dims.world_mesh
                if self.parallel_dims is not None
                else None
            ),
            num_steps=self.config.training.num_steps,
        )

    @contextlib.contextmanager
    def train_context(
        self,
    ) -> Generator[tuple[profile | None, MemoryProfiler | None], None, None]:
        with (
            self.model.train_mode(True),
            self.model.enable_activation_stats(
                self.config.metrics.model_metrics_freq == 1
            ),
            self.model.enable_timers(self.config.metrics.model_metrics_freq == 1),
            (
                torch_profiler_config.context(global_step=self.num_steps)
                if (torch_profiler_config := self.config.profiling) is not None
                else contextlib.nullcontext()
            ) as torch_profiler,
            (
                memory_profiler_config.context(global_step=self.num_steps)
                if (memory_profiler_config := self.config.memory_snapshot) is not None
                else contextlib.nullcontext()
            ) as memory_profiler,
        ):
            yield torch_profiler, memory_profiler

    @contextlib.contextmanager
    def train_step_context(self, step: int) -> Generator[None, None, None]:
        with contextlib.ExitStack() as stack:
            if (compile_config := self.config.optimizations.compile) is not None:
                stack.enter_context(compile_config.context())
            if (amp_config := self.config.optimizations.amp) is not None:
                stack.enter_context(amp_config.context(device_type))
            if (
                self.config.optimizations.compile is not None
                and isinstance(self.model, CompiledModuleBase)
                and self.config.optimizations.compile.disable_freq is not None
                and step % self.config.optimizations.compile.disable_freq == 0
            ):
                stack.enter_context(self.model.disable_compile())
            if (
                self.config.metrics.model_metrics_freq != 1
                and step % self.config.metrics.model_metrics_freq == 0
            ):
                stack.enter_context(self.model.enable_activation_stats())
                stack.enter_context(self.model.enable_timers())
            yield

    @contextlib.contextmanager
    def validation_context(self) -> Generator[None, None, None]:
        with (
            self.model.train_mode(False),
            self.model.enable_timers(False),
            contextlib.ExitStack() as stack,
        ):
            if (compile_config := self.config.optimizations.compile) is not None:
                stack.enter_context(compile_config.context())
            if (amp_config := self.config.optimizations.amp) is not None:
                stack.enter_context(amp_config.context(device_type))
            yield

    @jaxtyped(typechecker=beartype)
    def forward_backward_step(
        self,
        batch: BatchT,
        step: int,
        masked_loss_scale_factor: torch.Tensor,
        loss_scale_factor: torch.Tensor,
    ) -> torch.Tensor:
        # Non-PP forward / backward
        with self.train_step_context(step=step):
            with self.timers("forward", timer_type=TimerType.CUDA):
                loss = self.model(
                    batch=batch,
                    masked_loss_scale_factor=masked_loss_scale_factor,
                    loss_scale_factor=loss_scale_factor,
                )
            with self.timers("backward", timer_type=TimerType.CUDA):
                with (
                    self.model.enable_timers(False),
                    self.model.enable_activation_stats(False),
                ):
                    loss.backward()
            loss = loss.detach()
        return loss

    def optimizer_step(self) -> torch.Tensor:
        grad_norm = clip_grad_norm_(
            self.model.parameters(),
            self.config.training.max_norm,
            pp_mesh=(
                self.parallel_dims.meshes.get("pp")
                if self.parallel_dims is not None
                else None
            ),
        )
        if self.checkpoint_manager is not None:
            self.checkpoint_manager.wait_for_staging()
        for optimizer in self.optimizers:
            optimizer.step()
            optimizer.zero_grad()
        return grad_norm

    def train_step(self, step: int) -> int:
        if (
            self.config.optimizations.fp8 is not None
            and self.config.optimizations.fp8.quant_all_gather
        ):
            precompute_float8_dynamic_scale_for_ya_fsdp(self.model)
        # Save the current step learning rate for logging
        lr = self.lr_scheduler.get_last_lr()[0]

        with self.timers("data_loading", timer_type=TimerType.CPU):
            batches = [
                next(self.data_iterator).to(device_type, non_blocking=True)
                for _ in range(self.config.num_batches_per_train_step)
            ]

        # Total batch size for current step to scale loss with
        global_total_batch_masked_size = torch.tensor(
            [batch.masked_target_size for batch in batches], device=device_type
        ).sum()
        global_total_batch_size = torch.tensor(
            [batch.size for batch in batches], device=device_type
        ).sum()
        if self.parallel_dims is not None and self.parallel_dims.dp_enabled:
            torch.distributed.all_reduce(
                global_total_batch_masked_size,
                op=torch.distributed.ReduceOp.SUM,
                group=self.parallel_dims.meshes["dp"].get_group(),
            )
            torch.distributed.all_reduce(
                global_total_batch_size,
                op=torch.distributed.ReduceOp.SUM,
                group=self.parallel_dims.meshes["dp"].get_group(),
            )
        masked_loss_scale_factor = (
            1
            / global_total_batch_masked_size.clamp_min(1)
            * (self.parallel_dims.fsdp if self.parallel_dims is not None else 1)
        )
        loss_scale_factor = (
            1
            / global_total_batch_size
            * (self.parallel_dims.fsdp if self.parallel_dims is not None else 1)
        )
        if (pp_execution := self._pp_execution) is not None:
            losses, grad_norm = pp_execution.train_step(
                batches=batches,
                masked_loss_scale_factors=[masked_loss_scale_factor] * len(batches),
                loss_scale_factors=[loss_scale_factor] * len(batches),
                step_context=lambda: self.train_step_context(step=step),
            )
        else:
            losses = []
            for batch in batches:
                with self.timers("forward_backward", timer_type=TimerType.CUDA):
                    loss = self.forward_backward_step(
                        batch,
                        step=step,
                        masked_loss_scale_factor=masked_loss_scale_factor,
                        loss_scale_factor=loss_scale_factor,
                    )
                losses.append(loss)

        # Let CPU FLOP accounting overlap any outstanding gradient reduce-scatter.
        self._step_flops = (
            self._training_flops_counter.count_components(batches)
            if self._training_flops_counter is not None
            else None
        )

        # Reduce the data collected over gradient accumulation steps.
        loss = torch.sum(torch.stack(losses))
        if self.parallel_dims is not None and self.parallel_dims.fsdp_enabled:
            loss = loss / self.parallel_dims.meshes["fsdp"].size()

        if pp_execution is None:
            with self.timers("optimizer", timer_type=TimerType.CUDA):
                grad_norm = self.optimizer_step()
                self.lr_scheduler.step()

        # log metrics
        with self.timers(
            "metric_logging",
            timer_type=TimerType.CPU,
            cuda_sync=self.config.cuda_sync_timers,
        ):
            self.metrics_processor.log(
                metrics=[
                    Metric(
                        "loss",
                        value=loss.to("cpu", non_blocking=True),
                        short_name="loss",
                        format_str="{:7.4f}",
                        color=color.green,
                        reduce_op=ReduceOp.SUM,
                        allow_non_finite=self.config.metrics.allow_non_finite,
                    ),
                    Metric(
                        "grad_norm",
                        value=grad_norm.to("cpu", non_blocking=True),
                        short_name="grad_norm",
                        format_str="{:7.4f}",
                        color=color.orange,
                        allow_non_finite=self.config.metrics.allow_non_finite,
                    ),
                    Metric("lr", lr),
                    *(
                        (
                            Metric(
                                f"sample_index/{metric_source_tag}/min",
                                value=min(
                                    (
                                        index
                                        for batch in batches
                                        if batch.source_data is not None
                                        for index, source_index in zip(
                                            batch.sample_indices,
                                            batch.source_data.sample_source_indices,
                                            strict=True,
                                        )
                                        if source_index == metric_source_idx
                                    ),
                                    # A rank may get no samples of a source in a step,
                                    # but every rank must log the same metrics.
                                    default=sys.maxsize,
                                ),
                                reduce_op=ReduceOp.MIN,
                            )
                            for metric_source_idx, metric_source_tag in enumerate(
                                self.config.training.dataloader.source_tags
                            )
                        )
                        if self.config.training.dataloader.source_tags is not None
                        else ()
                    ),
                    *(
                        (
                            Metric(
                                f"sample_index/{metric_source_tag}/max",
                                value=max(
                                    (
                                        index
                                        for batch in batches
                                        if batch.source_data is not None
                                        for index, source_index in zip(
                                            batch.sample_indices,
                                            batch.source_data.sample_source_indices,
                                            strict=True,
                                        )
                                        if source_index == metric_source_idx
                                    ),
                                    default=-1,
                                ),
                                reduce_op=ReduceOp.MAX,
                            )
                            for metric_source_idx, metric_source_tag in enumerate(
                                self.config.training.dataloader.source_tags
                            )
                        )
                        if self.config.training.dataloader.source_tags is not None
                        else ()
                    ),
                    Metric(
                        "sample_size/min",
                        value=(
                            min(
                                size for batch in batches for size in batch.sample_sizes
                            )
                        ),
                        reduce_op=ReduceOp.MIN,
                    ),
                    Metric(
                        "sample_size/max",
                        value=(
                            max(
                                size for batch in batches for size in batch.sample_sizes
                            )
                        ),
                        reduce_op=ReduceOp.MAX,
                    ),
                ],
                step=step,
            )

        self.total_batch_size += int(global_total_batch_size.item())
        return sum(batch.size for batch in batches)

    def validate(self, step: int) -> None:
        self.event_logger.start(Event.EVAL)
        with (
            self.validation_context(),
            self.timers("validation", timer_type=TimerType.CUDA),
        ):
            for validator in self.validators:
                if validator.should_validate(step):
                    validator.validate(step=step)
        self.event_logger.finish(Event.EVAL)

    @record
    # `record` widens the return type to `bool | None`; it only ever returns or raises.
    def train(self) -> bool:  # type: ignore[override]  # noqa: PLR0912, PLR0915
        # torchdata's worker threads call torch.set_num_threads(1), which also
        # becomes the default that threads created later adopt. The autograd
        # threads are created at the first backward, so a checkpoint recompute
        # would run with a different thread count than the forward compiled with,
        # fail dynamo's global-state guard, and recompile inside the recompute
        # (flex attention then saves its tensors in a different order). Pin it so
        # every thread agrees.
        torch.set_num_threads(1)
        if self.num_steps >= self.config.training.num_steps_to_run:
            logger.info(
                f"Training already completed at step {self.num_steps}, nothing to run."
            )
            return False
        logger.info(f"Training starts at step {self.num_steps + 1}.")

        self.event_logger.start(
            Event.TRAIN, iteration_count=self.config.training.num_steps_to_run
        )
        interrupted = False

        if self.num_steps == 0:
            self.validate(step=0)

        with self.train_context() as (torch_profiler, memory_profiler):
            first_step = self.num_steps + 1

            for step in range(first_step, self.config.training.num_steps_to_run + 1):
                self.event_logger.start(Event.ITERATION, iteration=step)
                self._train_step_timer.start()

                if self.checkpoint_manager is not None and step != first_step:
                    with (
                        self.timers("initialization", timer_type=TimerType.CPU),
                        self.timers("checkpoint_loading", timer_type=TimerType.CPU),
                    ):
                        pass  # Necessary for correct rendering of plots

                with self.timers(
                    "garbage_collection",
                    timer_type=TimerType.CPU,
                    cuda_sync=self.config.cuda_sync_timers,
                ):
                    self.gc_handler.run(step)

                if self._pp_execution is not None:
                    self._pp_execution.set_profiling_state(torch_profiler)
                step_total_batch_size = self.train_step(step)
                self._train_step_timer.end()
                activation_stat_metrics = self.model.get_activation_stat_metrics(
                    allow_non_finite=self.config.metrics.allow_non_finite
                )
                self.model.reset_activation_stats()

                self.validate(step=step)

                self.num_steps = step

                if self.checkpoint_manager is not None:
                    with self.timers(
                        "checkpoint_saving",
                        timer_type=TimerType.CPU,
                        cuda_sync=self.config.cuda_sync_timers,
                    ):
                        interrupted = self.preemption_handler.is_requested()
                        if interrupted or self.checkpoint_manager.should_save(step):
                            self.save_checkpoint(step, force=interrupted)
                        self.checkpoint_manager.maybe_finish_save()

                with self.timers(
                    "metric_log",
                    timer_type=TimerType.CPU,
                    cuda_sync=self.config.cuda_sync_timers,
                ):
                    self.metrics_processor.log(
                        metrics=[
                            *self.get_metrics(step_total_batch_size),
                            *(
                                replace(metric, name=f"activations/{metric.name}")
                                for metric in activation_stat_metrics
                            ),
                        ],
                        step=step,
                    )

                with self.timers(
                    "metric_flush",
                    timer_type=TimerType.CPU,
                    cuda_sync=self.config.cuda_sync_timers,
                ):
                    if self.metrics_processor.should_flush(step) or step == first_step:
                        self.metrics_processor.flush()

                self.metrics_processor.log(
                    metrics=[
                        replace(metric, name=f"time/{metric.name}")
                        for metric in self.timers.get_metrics(
                            total_time=self._train_step_timer.total_time(
                                async_op=True, copy=False
                            ),
                            names=["metric_log", "metric_flush"],
                        )
                    ],
                    step=step,
                )

                self.timers.reset_all()
                self._train_step_timer = copy.deepcopy(self._train_step_timer)
                self._train_step_timer.reset()
                self.model.reset_activation_stats()
                self.model.reset_timers()

                # signal the profiler that the next profiling step has started
                if torch_profiler is not None:
                    torch_profiler.step()
                if memory_profiler is not None:
                    memory_profiler.step()

                # reduce timeout after first train step for faster signal
                # (assuming lazy init and compilation are finished)
                if step == first_step and self.parallel_dims is not None:
                    self.set_pg_timeouts(self.config.comm.train_timeout_seconds)

                self.event_logger.finish(Event.ITERATION, iteration=step)
                if interrupted:
                    logger.info(f"Interrupted at step {step}, stopping training.")
                    break

        if self.checkpoint_manager is not None:
            if not interrupted and not self.checkpoint_manager.should_save(step):
                self.save_checkpoint(step)
            self.checkpoint_manager.finish_save()

        self.metrics_processor.flush()

        if step == self.config.training.num_steps_to_run:
            self.metrics_processor.finish()
            self.event_logger.finish(Event.TRAIN)
            self.event_logger.finish(Event.RUN)
            logger.info("Training completed.")

        return interrupted

    def set_pg_timeouts(self, timeout_seconds: int) -> None:
        if self.parallel_dims is None:
            return
        self.parallel_dims.set_pg_timeouts(timeout=timedelta(seconds=timeout_seconds))

    def save_checkpoint(self, step: int, *, force: bool = False) -> None:
        assert self.checkpoint_manager is not None
        self.set_pg_timeouts(self.config.comm.save_timeout_seconds)
        begin = time.monotonic()
        logger.info("Saving the checkpoint (or staging if async is enabled).")
        self.checkpoint_manager.save(
            step,
            force=force,
            start_callback=partial(self.event_logger.start, Event.CHECKPOINT_SAVING),
            end_callback=partial(self.event_logger.finish, Event.CHECKPOINT_SAVING),
        )
        logger.info(
            "Finished saving the checkpoint (or staging if async is enabled)"
            f" in {time.monotonic() - begin:.2f} seconds."
        )
        self.set_pg_timeouts(self.config.comm.train_timeout_seconds)

    def _flops_precision(self) -> FlopPrecision:
        options = self.config.optimizations
        amp = options.amp
        autocast = amp is not None and amp.dtype in ("float16", "bfloat16")
        dtype: str | None = amp.dtype if autocast and amp is not None else None
        if (
            dtype is None
            and self.parallel_dims is not None
            and self.parallel_dims.fsdp_enabled
            and options.parallelism is not None
            and options.parallelism.fsdp is not None
        ):
            dtype = options.parallelism.fsdp.mp_policy.param_dtype
        if dtype is None:
            parameter = next(self.model.parameters(), None)
            dtype = (
                str(parameter.dtype).removeprefix("torch.")
                if parameter is not None
                else "bfloat16"
            )
        return FlopPrecision(
            dtype=cast("ComputeDtype", dtype),
            fp8=options.fp8 is not None,
            data_parallel_size=self.parallel_dims.dp
            if self.parallel_dims is not None
            else 1,
            autocast=autocast,
            context_parallel_size=(
                self.parallel_dims.cp if self.parallel_dims is not None else 1
            ),
            gqsa_cp_impl=(
                options.parallelism.cp.gqsa_cp_impl
                if options.parallelism is not None
                and options.parallelism.cp is not None
                else "a2a"
            ),
        )

    def _init_flops_counters(self) -> None:
        self._training_flops_counter = TrainingFlopsCounter(
            self.config.model,
            precision=self._flops_precision(),
            trainable_params_regex=self.config.optimizations.trainable_params_regex,
            activation_checkpointing=self.config.optimizations.activation_checkpointing,
            pipeline_parallel=(
                self.config.optimizations.parallelism is not None
                and self.config.optimizations.parallelism.experimental_pp is not None
            ),
        )
        if self._training_flops_counter.reason is None:
            logger.info(
                "MFU uses canonical model forward/backward FLOPs at the BF16 peak, "
                "excluding recompute. HFU estimates logical model execution "
                "FLOPs with precision weighting, backward reconstruction and checkpoint replay. "
                "Both exclude optimizer FLOPs and use the full training-step time; "
                "pointwise work and physical tile padding are excluded."
            )

    def get_metrics(self, step_total_batch_size: int) -> list[Metric]:
        non_data_parallel_size = (
            self.parallel_dims.non_data_parallel_size
            if self.parallel_dims is not None
            else 1
        )
        corrected_step_total_batch_size = step_total_batch_size / non_data_parallel_size
        iteration_flops = (
            self._step_flops / non_data_parallel_size
            if self._step_flops is not None
            else None
        )
        num_flops = iteration_flops.model_total if iteration_flops is not None else None

        hardware_num_flops = None
        hfu_peak = None
        execution = None
        recompute = None
        by_precision = None
        if iteration_flops is not None:
            execution = iteration_flops.execution
            recompute = iteration_flops.recompute
            by_precision = iteration_flops.by_precision
            hardware_num_flops = iteration_flops.total
            if by_precision is not None:
                hfu_peak = equivalent_peak_flops(
                    by_precision, self._gpu_precision_peak_flops
                )
        train_step_time = self._train_step_timer.total_time(async_op=True, copy=False)
        metrics: list[Metric] = []
        if num_flops is not None:
            metrics.append(Metric("flops/model", num_flops))
        if execution is not None and recompute is not None and by_precision is not None:
            metrics.extend(
                [
                    Metric(f"flops/{name}", value)
                    for name, value in (
                        ("hardware_model", execution.total),
                        ("hardware", by_precision.total),
                        ("recompute", recompute.total),
                        ("fp8", by_precision.fp8),
                        ("bf16", by_precision.bf16),
                    )
                ]
            )
        return [
            *metrics,
            Metric(
                "total_batch_size",
                value=self.total_batch_size,
                reduce_op=ReduceOp.MAX,
            ),
            *(
                replace(metric, name=f"time/train_step/{metric.name}")
                for metric in self._train_step_timer.get_metrics(
                    num_tokens=corrected_step_total_batch_size,
                    num_flops=num_flops,
                    gpu_peak_flops=self._gpu_peak_flops,
                    copy=False,
                    hardware_num_flops=hardware_num_flops,
                    hardware_peak_flops=hfu_peak,
                    with_short_names=True,
                )
            ),
            *(
                replace(metric, name=f"time/{metric.name}")
                for metric in self.timers.get_metrics(
                    total_time=train_step_time, exclude=["metric_log"]
                )
            ),
            *(
                replace(metric, name=f"time/model/{metric.name}")
                for metric in self.model.get_timer_metrics(total_time=train_step_time)
            ),
            *(
                replace(metric, name=f"memory/{metric.name}")
                for metric in self.device_memory_monitor.get_metrics()
            ),
        ]

    def state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "num_steps": self.num_steps,
            "total_batch_size": self.total_batch_size,
        }
        mesh = self.parallel_dims.world_mesh if self.parallel_dims is not None else None
        rank = mesh.get_local_rank() if mesh is not None else 0
        if any(cfg.all_ranks for cfg in self.metrics_processor.config.loggers):
            state["metrics_processor"] = {
                "world_size": mesh.size() if mesh is not None else 1,
                f"rank_{rank}": self.metrics_processor.state_dict(),
            }
        elif rank == 0:
            state["metrics_processor"] = self.metrics_processor.state_dict()
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.num_steps = state_dict["num_steps"]
        self.total_batch_size = state_dict["total_batch_size"]
        metrics = state_dict.get("metrics_processor")
        if metrics is None:
            return
        if "world_size" in metrics:
            mesh = (
                self.parallel_dims.world_mesh
                if self.parallel_dims is not None
                else None
            )
            world_size = mesh.size() if mesh is not None else 1
            if world_size != metrics["world_size"]:
                raise ValueError(
                    "Loggers with all_ranks=True require the same world_size on resume."
                )
            rank = mesh.get_local_rank() if mesh is not None else 0
            metrics = metrics[f"rank_{rank}"]
        self.metrics_processor.load_state_dict(metrics)

    def close(self) -> None:
        if self._pp_execution is not None:
            self._pp_execution.close()
        if self.metrics_processor is not None:
            self.metrics_processor.close()
        if self.checkpoint_manager is not None:
            self.checkpoint_manager.close()
        self.dataloader.close()
        for validator in self.validators:
            validator.close()
