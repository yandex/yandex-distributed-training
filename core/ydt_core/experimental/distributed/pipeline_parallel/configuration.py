"""Trainer configuration for acquiring and executing PP schedules."""

from dataclasses import dataclass
from typing import Any, Literal

import attrs
import cattrs
from cattrs.gen import make_dict_structure_fn

from .common import (
    ChunkPartitioningStrategy,
    FSDPGroupingStrategy,
)


@dataclass(frozen=True)
class ScheduleBuilderConfig:
    type: str
    config: Any

    def __post_init__(self) -> None:
        from .schedule_builders.registration.config import (  # noqa: PLC0415 - keep config imports independent of runtime
            validate_config,
        )

        validate_config(self)


@attrs.define
class NativeScheduleConfig:
    ordering_strategy: str = "sequential"
    group_by_residual: bool = False
    fuse_embed_head: bool = False
    checkpoint_activations: bool = False
    use_grad_w: bool = False
    p2p_backend: Literal["nccl", "yccl"] = "nccl"
    residual_boundary_ops: set[str] | None = None
    chunk_partitioning_strategy: ChunkPartitioningStrategy = "contiguous_balanced"
    fsdp_grouping_strategy: FSDPGroupingStrategy = "experts_shard"
    overlap_ep: bool = False
    overlap_ep_recompute: bool = False
    checkpointing_exceptions_op_names: list[str] | None = None
    zero_stage: Literal["1", "3"] = "1"
    enable_free_events: bool = True
    include_optimizer: bool = True


@attrs.define
class BuildScheduleSource:
    builder: NativeScheduleConfig | ScheduleBuilderConfig = attrs.field(
        factory=NativeScheduleConfig
    )
    mode: Literal["build"] = attrs.field(
        default="build", validator=attrs.validators.in_(("build",))
    )


@attrs.define
class LoadScheduleSource:
    path: str
    mode: Literal["load"] = attrs.field(
        default="load", validator=attrs.validators.in_(("load",))
    )

    def __attrs_post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path:
            raise ValueError("Schedule load path must be a nonempty string")


@attrs.define
class PPScheduleConfig:
    source: BuildScheduleSource | LoadScheduleSource = attrs.field(
        factory=BuildScheduleSource
    )
    save_path: str | None = attrs.field(
        default=None, validator=attrs.validators.optional(attrs.validators.min_len(1))
    )


@attrs.define
class PPRuntimeConfig:
    p2p_process_group_strategy: Literal["pairwise", "directional"] = "pairwise"
    p2p_nccl_max_ctas: int | None = attrs.field(
        default=None, validator=attrs.validators.optional(attrs.validators.gt(0))
    )


@attrs.define
class PPProfilingConfig:
    enabled: bool = False
    iterations: int = 1
    profile_memory: bool = True
    profile_cpu: bool = True
    profile_gpu: bool = True
    warmup_iterations: int = 1
    dump_profilers: bool = False
    dump_profiler_path: str | None = None


@attrs.define
class PPConfig:
    degree: int = -1
    n_microbatches: int = 1
    profiling: PPProfilingConfig | None = None
    schedule_config: PPScheduleConfig | None = None
    runtime: PPRuntimeConfig = attrs.field(factory=PPRuntimeConfig)
    meta_info_save_path: str | None = attrs.field(
        default=None, validator=attrs.validators.optional(attrs.validators.min_len(1))
    )
    """Optional path to dump the serialized PPMetaObjectsInfo after meta_run.

    The host integration resolves storage and calls :func:`pp_meta_io.save`.
    """
    meta_info_path: str | None = None
    yt_cluster: str | None = None
    """Legacy YDT transport setting, interpreted outside PP for ``//`` paths
    (:attr:`meta_info_path`, :attr:`meta_info_save_path`,
    :attr:`LoadScheduleSource.path`,
    :attr:`PPScheduleConfig.save_path`,
    :attr:`PPProfilingConfig.dump_profiler_path`).

    Required only when at least one of those paths is YT; ignored otherwise.
    """
    debug_mode: bool = False


def _structure_builder(
    raw: dict[str, Any], _: Any
) -> NativeScheduleConfig | ScheduleBuilderConfig:
    if not isinstance(raw, dict) or set(raw) != {"type", "config"}:
        raise ValueError("Schedule builder requires exactly type and config")
    if raw["type"] in ("native", "default"):
        return cattrs.structure(raw["config"], NativeScheduleConfig)
    from .schedule_builders.registration.config import (  # noqa: PLC0415 - keep config imports independent of runtime
        structure_schedule_config,
    )

    return structure_schedule_config(raw)


def _unstructure_builder(
    config: NativeScheduleConfig | ScheduleBuilderConfig,
) -> dict[str, Any]:
    if isinstance(config, NativeScheduleConfig):
        return {"type": "native", "config": cattrs.unstructure(config)}
    from .schedule_builders.registration.config import (  # noqa: PLC0415 - keep config imports independent of runtime
        unstructure_schedule_config,
    )

    return unstructure_schedule_config(config)


def _structure_source(
    raw: dict[str, Any], _: Any
) -> BuildScheduleSource | LoadScheduleSource:
    if not isinstance(raw, dict):
        raise TypeError("Schedule source must be a mapping")
    mode = raw.get("mode", "build")
    if mode == "build":
        return cattrs.structure(raw, BuildScheduleSource)
    if mode == "load":
        return cattrs.structure(raw, LoadScheduleSource)
    raise ValueError(f"Unknown schedule source mode {mode!r}")


def _unstructure_source(
    source: BuildScheduleSource | LoadScheduleSource,
) -> dict[str, Any]:
    if isinstance(source, BuildScheduleSource):
        return {"mode": "build", "builder": _unstructure_builder(source.builder)}
    return {"mode": "load", "path": source.path}


cattrs.register_structure_hook(
    NativeScheduleConfig | ScheduleBuilderConfig, _structure_builder
)
cattrs.register_unstructure_hook(
    NativeScheduleConfig | ScheduleBuilderConfig, _unstructure_builder
)
cattrs.register_structure_hook(
    BuildScheduleSource | LoadScheduleSource, _structure_source
)
cattrs.register_unstructure_hook(
    BuildScheduleSource | LoadScheduleSource, _unstructure_source
)


_structure_schedule = make_dict_structure_fn(PPScheduleConfig, cattrs.global_converter)


def _structure_schedule_config(raw: dict[str, Any], _: Any) -> PPScheduleConfig:
    if not isinstance(raw, dict):
        raise TypeError("Schedule configuration must be a mapping")
    legacy_fields = {field.name for field in attrs.fields(NativeScheduleConfig)} | {
        "schedule_source",
        "schedule_path",
        "schedule_save_path",
    }
    if legacy_fields.intersection(raw):
        if {"source", "save_path"}.intersection(raw):
            raise ValueError("Cannot mix old and new schedule configuration fields")
        data = dict(raw)
        mode = data.pop("schedule_source", "internal")
        path = data.pop("schedule_path", None)
        save_path = data.pop("schedule_save_path", None)
        native = cattrs.structure(data, NativeScheduleConfig)
        source: BuildScheduleSource | LoadScheduleSource
        if mode == "internal":
            source = BuildScheduleSource(builder=native)
        elif mode == "external":
            if not isinstance(path, str):
                raise ValueError("External schedule requires schedule_path")
            source = LoadScheduleSource(path=path)
        else:
            raise ValueError(f"Unknown legacy schedule source {mode!r}")
        return PPScheduleConfig(source=source, save_path=save_path)
    return _structure_schedule(raw, PPScheduleConfig)


cattrs.register_structure_hook(PPScheduleConfig, _structure_schedule_config)
# Preserve explicit source selection when dumping config, even for the native builder.
cattrs.register_unstructure_hook(
    PPScheduleConfig,
    lambda config: {
        "source": _unstructure_source(config.source),
        "save_path": config.save_path,
    },
)
_structure_pp = make_dict_structure_fn(PPConfig, cattrs.global_converter)


def _structure_pp_config(raw: dict[str, Any], _: Any) -> PPConfig:
    data = dict(raw)
    schedule = data.get("schedule_config")
    if isinstance(schedule, dict) and "p2p_process_group_strategy" in schedule:
        if "runtime" in data:
            raise ValueError(
                "Cannot mix old schedule runtime options with runtime config"
            )
        schedule = dict(schedule)
        data["runtime"] = {
            "p2p_process_group_strategy": schedule.pop("p2p_process_group_strategy")
        }
        data["schedule_config"] = schedule
    return _structure_pp(data, PPConfig)


cattrs.register_structure_hook(PPConfig, _structure_pp_config)
