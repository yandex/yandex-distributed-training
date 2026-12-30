import contextlib
import io
import logging
import os
import tempfile
import time
from collections.abc import Generator, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

import torch
import torch.distributed as dist
from torch.distributed.checkpoint._extension import StreamTransformExtension
from torch.distributed.checkpoint._hf_utils import SHARDED_DIR_NAME
from torch.distributed.checkpoint.filesystem import (
    FileSystemBase,
    FileSystemWriter,
    SerializationFormat,
)
from torch.distributed.checkpoint.hf_storage import (
    HuggingFaceStorageWriter,
)
from torch.distributed.device_mesh import DeviceMesh

from ydt_core.checkpoint.rank_local import WorldSizeCheckingReader
from ydt_core.device import device_type
from ydt_core.yt import YTPath

if TYPE_CHECKING:
    from _typeshed import StrPath

logger = logging.getLogger(__name__)


class YTFileSystem(FileSystemBase):
    def __init__(self, prefix: YTPath, sync: bool = True) -> None:
        self.prefix = prefix
        self.sync = sync

    @contextlib.contextmanager
    def create_stream(
        self, path: "StrPath", mode: str
    ) -> Generator[io.IOBase, None, None]:
        assert isinstance(path, str)
        if mode in ("rb", "r"):
            mode = cast("Literal['rb', 'r']", mode)
            with YTPath(
                path, cluster=self.prefix.cluster, yt_config=self.prefix.yt_config
            ).read_to_stream(mode) as stream:
                yield cast("io.IOBase", stream)
        elif mode in ("wb", "w"):
            mode = cast("Literal['wb', 'w']", mode)
            with YTPath(
                path, cluster=self.prefix.cluster, yt_config=self.prefix.yt_config
            ).write_from_stream(mode) as stream:
                yield cast("io.IOBase", stream)
        else:
            raise ValueError(
                "YTFileSystem only supports streams with 'rb', 'r', 'wb' and 'w' modes."
            )

    def concat_path(self, path: "StrPath", suffix: str) -> "StrPath":
        assert isinstance(path, str)
        from yt.wrapper import ypath_join  # noqa: PLC0415

        return cast("str", ypath_join(path, suffix))

    def rename(self, path: "StrPath", new_path: "StrPath") -> None:
        assert isinstance(path, str) and isinstance(new_path, str)
        self.prefix.joinpath(path).rename(
            YTPath(
                new_path, cluster=self.prefix.cluster, yt_config=self.prefix.yt_config
            )
        )

    def init_path(self, path: "StrPath", **kwargs: Any) -> "StrPath":
        return path

    def mkdir(self, path: "StrPath") -> None:
        assert isinstance(path, str)
        self.prefix.joinpath(path).mkdir(parents=True, exist_ok=True, sync=self.sync)

    @classmethod
    def validate_checkpoint_id(cls, checkpoint_id: "StrPath") -> bool:
        return True

    def exists(self, path: "StrPath") -> bool:
        assert isinstance(path, str)
        return self.prefix.joinpath(path).exists(sync=False)

    def rm_file(self, path: "StrPath") -> None:
        assert isinstance(path, str)
        self.prefix.joinpath(path).unlink()


class YTFileSystemReader(WorldSizeCheckingReader):
    def __init__(self, path: YTPath):
        super().__init__(path=path.path)
        self.fs = YTFileSystem(path)  # type: ignore[assignment]
        self.path = self.fs.init_path(path.path)

    @classmethod
    def validate_checkpoint_id(cls, checkpoint_id: "StrPath") -> bool:
        return YTFileSystem.validate_checkpoint_id(checkpoint_id)


class YTFileSystemWriter(FileSystemWriter):
    def __init__(
        self,
        path: YTPath,
        single_file_per_rank: bool = True,
        sync_files: bool = True,
        thread_count: int = 1,
        per_thread_copy_ahead: int = 10_000_000,
        cache_staged_state_dict: bool = False,
        overwrite: bool = True,
        _extensions: Sequence[StreamTransformExtension] | None = None,
        serialization_format: SerializationFormat = SerializationFormat.TORCH_SAVE,
    ):
        super().__init__(
            path=path.path,
            single_file_per_rank=single_file_per_rank,
            sync_files=sync_files,
            thread_count=thread_count,
            per_thread_copy_ahead=per_thread_copy_ahead,
            cache_staged_state_dict=cache_staged_state_dict,
            overwrite=overwrite,
            _extensions=_extensions,
            serialization_format=serialization_format,
        )
        self.fs = YTFileSystem(path)  # type: ignore[assignment]
        self.path = self.fs.init_path(path.path)

    @classmethod
    def validate_checkpoint_id(cls, checkpoint_id: "StrPath") -> bool:
        return YTFileSystem.validate_checkpoint_id(checkpoint_id)


class YTHuggingFaceStorageWriter(HuggingFaceStorageWriter):
    def __init__(
        self,
        path: YTPath,
        fqn_to_index_mapping: dict[str, int] | None = None,
        thread_count: int = 1,
        save_distributed: bool = False,
        enable_consolidation: bool = False,
        thread_count_consolidation: int = 1,
    ) -> None:
        super().__init__(
            path=path.path,
            fqn_to_index_mapping=fqn_to_index_mapping,
            thread_count=thread_count,
            save_distributed=save_distributed,
            enable_consolidation=enable_consolidation,
            thread_count_consolidation=thread_count_consolidation,
        )
        self.fs = YTFileSystem(path, sync=False)  # type: ignore[assignment]
        self.path = self.fs.init_path(path.path)
        if self.enable_consolidation:
            self.consolidated_output_path = str(self.path)
            self.path = self.fs.concat_path(self.path, SHARDED_DIR_NAME)

    @classmethod
    def validate_checkpoint_id(cls, checkpoint_id: "StrPath") -> bool:
        return YTFileSystem.validate_checkpoint_id(checkpoint_id)


@contextlib.contextmanager
def temp_dir(node_mesh: DeviceMesh | None = None) -> Generator[str, None, None]:
    with contextlib.ExitStack() as stack:
        if node_mesh is None or node_mesh["intra"].get_local_rank() == 0:
            path = stack.enter_context(tempfile.TemporaryDirectory())
            object_list: list[str | None] = [path]
        else:
            object_list = [None]
        if node_mesh is not None:
            dist.broadcast_object_list(
                object_list, group_src=0, group=node_mesh.get_group("intra")
            )
        (path,) = cast("list[str]", object_list)
        yield path
        if node_mesh is not None:
            dist.barrier(group=node_mesh.get_group("intra"))


@contextlib.contextmanager
def temp_local_yt_dir(
    input_dir: YTPath, node_mesh: DeviceMesh | None = None
) -> Generator[str, None, None]:
    with temp_dir(node_mesh=node_mesh) as output_dir:
        if node_mesh is None or node_mesh.get_rank() == 0:
            paths = [
                path
                for path in input_dir.iterdir()
                if path.get_attribute("type") == "file"
            ]
            path_to_size = {
                path: cast("int", path.get_attribute("uncompressed_data_size"))
                for path in paths
            }
            object_list: list[tuple[list[YTPath], dict[YTPath, int]] | None] = [
                (paths, path_to_size)
            ]
        else:
            object_list = [None]
        if node_mesh is not None:
            dist.broadcast_object_list(object_list, src=0)
        ((paths, path_to_size),) = cast(
            "list[tuple[list[YTPath], dict[YTPath, int]]]", object_list
        )
        path_to_data, path_to_src_rank = download_files(
            paths,
            output_dir=output_dir,
            node_mesh=node_mesh,
        )
        if node_mesh is not None and node_mesh["inter"].size() > 1:
            assert path_to_src_rank is not None
            broadcast_files(
                paths,
                path_to_src_rank=path_to_src_rank,
                path_to_size=path_to_size,
                path_to_data=path_to_data,
                output_dir=output_dir,
                node_mesh=node_mesh,
            )
        if node_mesh is not None:
            dist.barrier(group=node_mesh.get_group("intra"))
        yield output_dir


def download_files(
    paths: list[YTPath],
    output_dir: str,
    node_mesh: DeviceMesh | None = None,
) -> tuple[dict[YTPath, bytes], dict[YTPath, int] | None]:
    if node_mesh is not None:
        path_to_src_rank = {
            path: index % node_mesh.size() for index, path in enumerate(paths)
        }
        paths_to_download = [
            path
            for path, src_rank in path_to_src_rank.items()
            if src_rank == node_mesh.get_rank()
        ]
    else:
        path_to_src_rank = None
        paths_to_download = paths
    path_to_data: dict[YTPath, bytes] = {}
    for path in paths_to_download:
        begin = time.monotonic()
        logger.info(f"Downloading {path}.")
        with open(os.path.join(output_dir, path.name), "wb") as f:
            f.write(data := path.read_file().read())
            path_to_data[path] = data
        logger.info(
            f"Finished downloading {path} in {time.monotonic() - begin:.2f} seconds."
        )
    return path_to_data, path_to_src_rank


def broadcast_files(
    paths: list[YTPath],
    path_to_src_rank: dict[YTPath, int],
    path_to_size: dict[YTPath, int],
    path_to_data: dict[YTPath, bytes],
    output_dir: str,
    node_mesh: DeviceMesh,
) -> None:
    inter_node_group_ranks = dist.get_process_group_ranks(node_mesh.get_group("inter"))
    for path in (
        path for path in paths if path_to_src_rank[path] in inter_node_group_ranks
    ):
        begin = time.monotonic()
        if (src_rank := path_to_src_rank[path]) == node_mesh.get_rank():
            logger.info(f"Broadcasting {path}.")
            data = torch.frombuffer(path_to_data[path], dtype=torch.uint8).to(
                device_type
            )
        else:
            data = torch.empty(
                path_to_size[path], dtype=torch.uint8, device=device_type
            )
        dist.broadcast(data, src=src_rank, group=node_mesh.get_group("inter"))
        if src_rank != node_mesh.get_rank():
            with open(os.path.join(output_dir, path.name), "wb") as f:
                f.write(data.to("cpu").numpy().tobytes())
        if src_rank == node_mesh.get_rank():
            logger.info(
                f"Finished broadcasting {path} in {time.monotonic() - begin:.2f} seconds."
            )
