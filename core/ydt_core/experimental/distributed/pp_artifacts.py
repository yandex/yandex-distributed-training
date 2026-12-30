"""YDT transport for PP metadata, schedules, and profiling artifacts."""

from __future__ import annotations

import logging
import posixpath
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import torch.distributed as dist

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from ydt_core.distributed.parallel_dims import ParallelDims
    from ydt_core.experimental.distributed.pipeline_parallel.configuration import (
        PPConfig,
    )
    from ydt_core.experimental.distributed.pipeline_parallel.meta_run.meta_object_manager import (
        PPMetaObjectsInfo,
    )
    from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders import (
        Schedule,
    )
    from ydt_core.yt import YTConfig, YTPath

logger = logging.getLogger(__name__)


def _yt_path(path: str, cluster: str | None, yt_config: YTConfig | None) -> YTPath:
    from ydt_core.yt import YTPath  # noqa: PLC0415

    if cluster is None:
        raise ValueError(f"{path!r} is a YT path but PPConfig.yt_cluster is not set.")
    return YTPath(path=path, cluster=cluster, yt_config=yt_config)


@contextmanager
def local_artifact(
    path: str,
    cluster: str | None,
    *,
    yt_config: YTConfig | None,
    write: bool = False,
) -> Generator[Path, None, None]:
    """Expose a local filename; finish YT transfers before leaving the context."""
    if not path.startswith("//"):
        yield Path(path)
        return
    remote = _yt_path(path, cluster, yt_config)
    with (
        remote.write_from_temporary_file() if write else remote.read_to_temporary_file()
    ) as temporary:
        yield Path(temporary)


def save_artifact(
    path: str,
    cluster: str | None,
    *,
    yt_config: YTConfig | None,
    write: Callable[[Path], None],
) -> None:
    """Report the rank-zero write result after the local file or YT upload closes."""
    distributed = dist.is_initialized() and dist.get_world_size() > 1
    if not distributed or dist.get_rank() == 0:
        try:
            with local_artifact(
                path, cluster, yt_config=yt_config, write=True
            ) as local:
                write(local)
        except Exception as exc:
            if distributed:
                message = (
                    f"Failed to save {path!r} on rank 0: {type(exc).__name__}: {exc}"
                )
                dist.broadcast_object_list([message], src=0)
            raise
    if distributed:
        status: list[str | None] = [None]
        dist.broadcast_object_list(status, src=0)
        if status[0] is not None:
            raise RuntimeError(status[0])


def _same_path(first: str | None, second: str | None) -> bool:
    if not first or not second or first.startswith("//") != second.startswith("//"):
        return False
    if first.startswith("//"):
        return posixpath.normpath(first) == posixpath.normpath(second)
    src, dst = Path(first), Path(second)
    return src.resolve() == dst.resolve() or (
        src.exists() and dst.exists() and src.samefile(dst)
    )


def validate_artifact_paths(pp_config: PPConfig) -> None:
    """Check active metadata and schedule paths before either artifact is written."""
    from .pipeline_parallel.configuration import LoadScheduleSource  # noqa: PLC0415

    schedule = pp_config.schedule_config
    if schedule is None:
        return
    source = schedule.source
    load_path = source.path if isinstance(source, LoadScheduleSource) else None
    if _same_path(load_path, schedule.save_path):
        raise ValueError("Schedule input and output paths must differ.")
    metadata = pp_config.meta_info_path or pp_config.meta_info_save_path
    if _same_path(metadata, schedule.save_path) or (
        pp_config.meta_info_path is None and _same_path(metadata, load_path)
    ):
        raise ValueError("Metadata and schedule paths must differ.")


def build_pp_schedule(
    pp_config: PPConfig,
    meta_object_info: PPMetaObjectsInfo,
    parallel_dims: ParallelDims,
    *,
    yt_config: YTConfig | None = None,
    fsdp_enabled: bool = False,
) -> Schedule:
    """Bind YDT storage to the PP builder while preserving its rank-zero writes."""
    from ydt_core.experimental.distributed.pipeline_parallel import (  # noqa: PLC0415
        _build_pp_schedule as build,
    )
    from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders import (  # noqa: PLC0415
        load_schedule,
        save_schedule,
    )

    validate_artifact_paths(pp_config)

    def load(path: str) -> Schedule:
        with local_artifact(path, pp_config.yt_cluster, yt_config=yt_config) as local:
            return load_schedule(local)

    def save(schedule: Schedule, path: str) -> None:
        save_artifact(
            path,
            pp_config.yt_cluster,
            yt_config=yt_config,
            write=lambda local: save_schedule(schedule, local),
        )

    return build(
        pp_config,
        meta_object_info,
        parallel_dims,
        fsdp_enabled=fsdp_enabled,
        load=load,
        save=save,
    )


def make_artifact_writer(
    root: str,
    cluster: str | None,
    *,
    yt_config: YTConfig | None,
) -> Callable[[Path, Path], None]:
    """Create a synchronous, best-effort sink for per-rank profiler files."""
    destination = (
        _yt_path(root, cluster, yt_config) if root.startswith("//") else Path(root)
    )
    created: set[str] = set()

    def persist(source: Path, relative: Path) -> None:
        try:
            if isinstance(destination, Path):
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
            else:
                directory = destination.joinpath(str(relative.parent))
                if directory.path not in created:
                    directory.mkdir(parents=True, exist_ok=True, sync=False)
                    created.add(directory.path)
                with source.open("rb") as stream:
                    destination.joinpath(str(relative)).write_file(stream)
        except Exception:
            logger.warning(
                "Failed to persist profiler artifact %s/%s",
                root,
                relative,
                exc_info=True,
            )

    return persist
