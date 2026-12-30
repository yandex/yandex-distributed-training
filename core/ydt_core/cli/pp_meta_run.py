import logging
import sys
from collections.abc import Callable, Sequence
from datetime import timedelta
from typing import Any

import torch.distributed as dist

from ydt_core.compile import CompileConfig
from ydt_core.data.batch import Batch
from ydt_core.device import device_type
from ydt_core.distributed.init import init_distributed, set_determinism
from ydt_core.experimental.distributed.pipeline_parallel import (
    BuildScheduleSource,
)
from ydt_core.experimental.distributed.pp_artifacts import (
    build_pp_schedule,
    validate_artifact_paths,
)
from ydt_core.experimental.distributed.pp_meta_run import (
    meta_run as _meta_run,
)

from .trainer import TrainerCli

logger = logging.getLogger(__name__)
meta_run: Callable[..., Any] = _meta_run


def run_meta(trainer_config: Any) -> None:
    parallelism = trainer_config.optimizations.parallelism
    if parallelism is None or parallelism.experimental_pp is None:
        raise ValueError("Meta run requires experimental_pp configuration.")
    pp_config = parallelism.experimental_pp
    if pp_config.meta_info_path is not None:
        raise ValueError(
            "Meta-run entrypoint generates metadata; meta_info_path must be absent."
        )
    if pp_config.meta_info_save_path is None:
        raise ValueError(
            "PP meta-run requires meta_info_save_path to persist generated metadata."
        )

    schedule_config = pp_config.schedule_config
    build_schedule = (
        schedule_config is not None and schedule_config.save_path is not None
    )
    if build_schedule and not isinstance(schedule_config.source, BuildScheduleSource):
        raise ValueError("Meta-run schedule output requires source.mode=build.")

    validate_artifact_paths(pp_config)
    init_distributed(
        sm_carveout=trainer_config.comm.sm_carveout,
        deepgemm_sm_carveout=trainer_config.comm.deepgemm_sm_carveout,
    )
    completed = False
    try:
        parallel_dims = parallelism.build_parallel_dims()
        parallel_dims.set_pg_timeouts(
            timeout=timedelta(seconds=trainer_config.comm.init_timeout_seconds)
        )
        with set_determinism(
            seed=trainer_config.seed,
            deterministic=trainer_config.deterministic,
            parallel_dims=parallel_dims,
        ):
            metadata = meta_run(
                trainer_config,
                pp_config,
                device_type,
                profiling_config=pp_config.profiling,
            )
            if build_schedule:
                build_pp_schedule(
                    pp_config,
                    metadata,
                    parallel_dims,
                    yt_config=trainer_config.yt_config,
                    fsdp_enabled=parallelism.fsdp is not None,
                )
        completed = True
    finally:
        if dist.is_initialized():
            if completed:
                dist.barrier()
            dist.destroy_process_group()
            logger.info("Process group destroyed.")


class PPMetaRunCli[BatchT: Batch, CompileConfigT: CompileConfig](
    TrainerCli[BatchT, CompileConfigT]
):
    def run(self, args: Sequence[str] = sys.argv[1:]) -> None:
        run_meta(self.parse_config(args))
