from __future__ import annotations

import copy
from contextlib import closing, nullcontext
from dataclasses import fields
from typing import TYPE_CHECKING, Any, cast

import torch

from ydt_core.experimental.distributed.pipeline_parallel.common import DTYPE_MAP
from ydt_core.experimental.distributed.pipeline_parallel.configuration import (
    BuildScheduleSource,
    NativeScheduleConfig,
    PPConfig,
    PPProfilingConfig,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.dispatch_guard import (
    require_pp_wrapped_tensor_operations,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.execution import (
    _MetaRunSession,
    _ProfilingPass,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_meta_io import (
    load as load_meta_info,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_meta_io import (
    save as _save_meta_info_to_file,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.profiling import (
    ProfilingKind,
)
from ydt_core.experimental.distributed.pipeline_parallel.resources import (
    parallelism_metadata,
)
from ydt_core.experimental.distributed.pipeline_parallel.utils import proxy_scalar
from ydt_core.experimental.distributed.pp_artifacts import (
    local_artifact,
    make_artifact_writer,
    save_artifact,
    validate_artifact_paths,
)
from ydt_core.experimental.distributed.pp_tensor_ops import (
    build_ydt_tensor_operations,
    prepare_model_parameters_for_analysis,
)
from ydt_core.jaxtyping import jaxtyping_disable

if TYPE_CHECKING:
    from collections.abc import Callable

    from ydt_core.data.batch import LMBatch
    from ydt_core.distributed import ParallelismConfig
    from ydt_core.distributed.parallel_dims import ParallelDims
    from ydt_core.experimental.distributed.pipeline_parallel.meta_run.meta_object_manager import (
        PPMetaObjectsInfo,
    )
    from ydt_core.experimental.distributed.pipeline_parallel.tensor_ops import (
        TensorOperations,
    )
    from ydt_core.trainer import TrainerConfigBase
    from ydt_core.yt import YTConfig


def proxy_batch_scalars[T](batch: T) -> T:
    """Replace every ``int``/``str``/``bool`` leaf of ``batch`` with a proxy.

    Batch-derived scalars then thread through the model during meta-run with
    unique identity (see :class:`ScalarProxy`): flatten via the batch's
    registered pytree, proxy the scalar leaves, and reconstruct. Tensors /
    ``None`` / other leaves are untouched.
    """
    from torch.utils._pytree import tree_flatten, tree_unflatten  # noqa: PLC0415

    leaves, spec = tree_flatten(batch)
    return cast("T", tree_unflatten([proxy_scalar(leaf) for leaf in leaves], spec))


def _save_meta_info(
    meta_object_info: PPMetaObjectsInfo,
    save_path: str,
    cluster: str | None,
    *,
    yt_config: YTConfig | None,
) -> None:
    save_artifact(
        save_path,
        cluster,
        yt_config=yt_config,
        write=lambda path: _save_meta_info_to_file(meta_object_info, path),
    )


def _load_meta_info(
    load_path: str, cluster: str | None, *, yt_config: YTConfig | None
) -> PPMetaObjectsInfo:
    """Deserialize meta info from ``load_path`` (local or YT).

    Mirrors :func:`_save_meta_info`: paths starting with ``//`` are routed
    through :class:`YTPath` and streamed into a temp file before being
    parsed with :func:`load_meta_info`. All ranks read independently.
    """
    with local_artifact(load_path, cluster, yt_config=yt_config) as path:
        return load_meta_info(path)


def build_ydt_analysis_model(
    config: TrainerConfigBase[Any, Any],
    parallel_dims: ParallelDims,
    analysis: _MetaRunSession,
    *,
    device: torch.device,
    dtype: torch.dtype,
    max_sequence_length: int,
) -> Any:
    model = config.model.build_module()
    # FSDP owns and moves parameter storage, while meta-run deliberately
    # deallocates that storage below and materializes it per stage. Apply
    # graph-affecting optimizations (including CP/EP), but leave FSDP for
    # the real PPModel built from the resulting metadata.
    meta_parallelism = copy.copy(
        cast("ParallelismConfig", config.optimizations.parallelism)
    )
    meta_parallelism.fsdp = None
    meta_opt_config = copy.copy(config.optimizations)
    meta_opt_config.parallelism = meta_parallelism
    meta_opt_config.apply(model, parallel_dims=parallel_dims)
    prepare_model_parameters_for_analysis(
        model,
        device=device,
        dtype=dtype,
        fp8_enabled=config.optimizations.fp8 is not None,
        state=analysis.analysis_state,
    )
    analysis.register_model(model)
    print("Total parameters:", sum(p.numel() for p in model.parameters()))
    with torch.device(device):
        for module in model.modules():
            if not hasattr(module, "maybe_extend_freq_cis"):
                continue
            cast("Callable[..., None]", module.warm_up_buffers)(
                max_position_idx=max_sequence_length - 1
            )
    return model


def meta_run(
    config: TrainerConfigBase[Any, Any],
    pp_config: PPConfig,
    device: torch.device | str,
    *,
    profiling_config: PPProfilingConfig | None = None,
    tensor_operations: TensorOperations | None = None,
) -> PPMetaObjectsInfo:
    validate_artifact_paths(pp_config)
    opt_config = config.optimizations
    parallelism = cast("ParallelismConfig", opt_config.parallelism)
    if parallelism.ep is not None and getattr(parallelism.ep.ep_impl, "async_op", True):
        raise ValueError("Pipeline parallelism requires synchronous all-gather EP.")
    if pp_config.meta_info_path is not None:
        meta_object_info = _load_meta_info(
            pp_config.meta_info_path, pp_config.yt_cluster, yt_config=config.yt_config
        )
        return meta_object_info
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    operations = (
        tensor_operations
        if tensor_operations is not None
        else build_ydt_tensor_operations()
    )
    fsdp = parallelism.fsdp
    param_dtype = fsdp.mp_policy.param_dtype if fsdp is not None else "float32"
    dtype = cast(
        "torch.dtype",
        DTYPE_MAP[param_dtype] if isinstance(param_dtype, str) else param_dtype,
    )
    parallel_dims = parallelism.build_parallel_dims()
    assert parallelism.experimental_pp is not None
    schedule_config = pp_config.schedule_config
    source = schedule_config.source if schedule_config is not None else None
    gradw_enabled = (
        isinstance(source, BuildScheduleSource)
        and isinstance(source.builder, NativeScheduleConfig)
        and source.builder.use_grad_w
    )
    dataloader = config.training.dataloader.build_iterable(
        prefetch_scale_factor=1,
        parallel_dims=parallel_dims,
    )
    with closing(dataloader) if hasattr(dataloader, "close") else nullcontext():
        batch: LMBatch = next(iter(dataloader)).to(device)
    batch = proxy_batch_scalars(batch)
    loss_scale_factor = torch.tensor(1.0 / batch.size, device=device)
    inputs = {f.name: getattr(batch, f.name) for f in fields(batch)}
    # TrainModel forwards this scale to auxiliary losses; the schedule runner
    # applies the masked-loss scale at the scalar-loss stage.
    inputs["loss_scale_factor"] = loss_scale_factor
    max_sequence_length = (
        config.training.dataloader.max_sample_size
        or cast("Any", batch).max_sequence_length
    )
    passes = []
    if profiling_config is not None and getattr(profiling_config, "enabled", False):
        iterations = max(1, int(getattr(profiling_config, "iterations", 1)))
        warmup_iterations = max(
            0, int(getattr(profiling_config, "warmup_iterations", 1))
        )
        for kind, field in (
            (ProfilingKind.MEMORY, "profile_memory"),
            (ProfilingKind.CPU, "profile_cpu"),
            (ProfilingKind.GPU, "profile_gpu"),
        ):
            if getattr(profiling_config, field, True):
                passes.append(_ProfilingPass(kind, warmup_iterations, iterations))
    with (
        jaxtyping_disable(),
        _MetaRunSession(
            device=device,
            tensor_operations=operations,
            enable_grad_w=gradw_enabled,
            local_world_size=parallel_dims.local_world_size,
            parallelism=parallelism_metadata(parallel_dims),
        ) as analysis,
    ):
        if profiling_config is not None and getattr(profiling_config, "enabled", False):
            dump_path = getattr(profiling_config, "dump_profiler_path", None)
            if getattr(profiling_config, "dump_profilers", False) and dump_path:
                analysis.controller.profiler_manager.set_artifact_writer(
                    make_artifact_writer(
                        dump_path, pp_config.yt_cluster, yt_config=config.yt_config
                    )
                )
        with analysis.initialization():
            model = build_ydt_analysis_model(
                config,
                parallel_dims,
                analysis,
                device=device,
                dtype=dtype,
                max_sequence_length=max_sequence_length,
            )

        def forward_backward() -> torch.Tensor:
            with require_pp_wrapped_tensor_operations("analysis forward"):
                loss: torch.Tensor = model(
                    batch=batch, loss_scale_factor=loss_scale_factor
                )
            loss.backward()
            return loss

        metadata = analysis.run(forward_backward, inputs, passes)
    save_path = pp_config.meta_info_save_path
    if save_path:
        _save_meta_info(
            metadata, save_path, pp_config.yt_cluster, yt_config=config.yt_config
        )
    return metadata
