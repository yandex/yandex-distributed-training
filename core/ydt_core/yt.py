import codecs
import contextlib
import functools
import io
import logging
import os
import tempfile
from collections.abc import Callable, Generator
from typing import TYPE_CHECKING, Any, BinaryIO, Literal, cast, overload

import attrs
import torch
import tyro

from ydt_core.registry import Registry

if TYPE_CHECKING:
    from yt.wrapper import TablePath, YtClient
    from yt.wrapper.default_config import DefaultConfigType
    from yt.wrapper.response_stream import ResponseStreamWithReadRow

logger = logging.getLogger(__name__)


class NonClosingBytesIO(io.BytesIO):
    def close(self) -> None:
        pass


type Cluster = str


@attrs.frozen
class YTEnvironment:
    clusters: frozenset[str] | None = None
    default_proxy_role: str | None = None
    local_rpc_client: bool = False
    get_node_attributes: Callable[[], dict[str, Any] | None] = attrs.field(
        default=lambda: None
    )


yt_environment_registry = Registry[YTEnvironment](entry_point_group="ydt.yt")
_DEFAULT_ENVIRONMENT = YTEnvironment()


def _environment() -> YTEnvironment:
    return yt_environment_registry.default or _DEFAULT_ENVIRONMENT


@attrs.define(slots=False)
class YTConfig:
    proxy_role_map: dict[str, str] = attrs.field(factory=dict)
    default_proxy_role: str | None = attrs.field(
        factory=lambda: _environment().default_proxy_role
    )
    local_rpc_client: bool = attrs.field(
        factory=lambda: _environment().local_rpc_client
    )
    enable_read_parallel: bool = True
    row_count_from_cache: bool = True
    enable_write_parallel: bool = False

    @staticmethod
    def get_node_attributes() -> dict[str, Any] | None:
        # Resolve metadata on the creating rank, never from a saved training config.
        return _environment().get_node_attributes()

    def build_config(self, cluster: Cluster) -> "DefaultConfigType":
        import yt.wrapper.native_driver as yt_native_driver  # noqa: PLC0415
        from yt.wrapper.default_config import (  # noqa: PLC0415
            DefaultConfigRetriesType,
            DefaultConfigType,
        )

        proxy_role = self.get_proxy_role(cluster)

        backend, enable_rpc_proxy_in_job_proxy, driver_config = None, False, None
        if self.local_rpc_client and os.getenv("YT_JOB_PROXY_SOCKET_PATH"):
            native_driver_pid = getattr(
                yt_native_driver, "driver_bindings_imported_with_pid", None
            )
            if native_driver_pid is not None and native_driver_pid != os.getpid():
                logger.warning(
                    "Attempted to enable local rpc yt client, but was rejected because of possible fork"
                )
            else:
                backend, enable_rpc_proxy_in_job_proxy = "rpc", True
                driver_config = {
                    "default_streaming_stall_timeout": 35 * 60 * 1000
                }  # YIML-989

        return DefaultConfigType(
            backend=backend,
            enable_rpc_proxy_in_job_proxy=enable_rpc_proxy_in_job_proxy,
            read_parallel=DefaultConfigType.DefaultConfigReadParallelType(
                enable=self.enable_read_parallel,
                max_thread_count=32,
                data_size_per_thread=256 * 1024 * 1024,
            ),
            read_retries=DefaultConfigType.DefaultConfigReadRetriesType(
                create_transaction_and_take_snapshot_lock=False
            ),
            write_parallel=DefaultConfigType.DefaultConfigWriteParallelType(
                enable=self.enable_write_parallel,
                max_thread_count=32,
            ),
            driver_config=driver_config,
            proxy=DefaultConfigType.DefaultConfigProxyType(
                commands_with_framing=["read_table", "read_file", "write_file"],
                heavy_request_timeout=60 * 1000,
                request_timeout=60 * 1000,
                retries=DefaultConfigRetriesType(total_timeout=5 * 60 * 1000),
                accept_encoding="identity",
                content_encoding="identity",
                **(
                    {"proxy_discovery_url": f"hosts?role={proxy_role}"}
                    if proxy_role is not None
                    else {}
                ),
            ),
        )

    def get_proxy_role(self, cluster: Cluster) -> str | None:
        return self.proxy_role_map.get(cluster, self.default_proxy_role)


@attrs.define(slots=False, frozen=True)
class YTPath:
    path: str
    cluster: Cluster = attrs.field(kw_only=True)
    yt_config: YTConfig | None = attrs.field(
        default=tyro.constructors.MISSING_NONPROP, hash=False
    )

    @cluster.validator
    def validate_cluster(self, attribute: "attrs.Attribute[str]", value: str) -> None:
        clusters = _environment().clusters
        if not value or (clusters is not None and value not in clusters):
            raise ValueError(f"Unsupported YT cluster {value!r}")

    @property
    def resolved_config(self) -> YTConfig | None:
        # A standalone path has no parent config to inherit from. Explicit None
        # still selects the client's own defaults.
        if self.yt_config is tyro.constructors.MISSING_NONPROP:
            return YTConfig()
        return self.yt_config

    @property
    def proxy_role(self) -> str | None:
        config = self.resolved_config
        return config.get_proxy_role(self.cluster) if config is not None else None

    @property
    def name(self) -> str:
        from yt.wrapper import ypath_split  # noqa: PLC0415

        return cast("str", ypath_split(self.path)[-1])

    @functools.cached_property
    def _client(self) -> "YtClient":
        from yt.wrapper import YtClient  # noqa: PLC0415

        config = self.resolved_config
        return YtClient(
            proxy=self.cluster,
            config=config.build_config(self.cluster) if config is not None else None,
        )

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_client", None)
        return state

    def joinpath(self, key: str) -> "YTPath":
        from yt.wrapper import ypath_join  # noqa: PLC0415

        return YTPath(
            ypath_join(self.path, key), cluster=self.cluster, yt_config=self.yt_config
        )

    def rename(self, target: "YTPath") -> None:
        assert target.cluster == self.cluster
        self._client.move(self.path, target.path)

    def mkdir(
        self, parents: bool = False, exist_ok: bool = False, sync: bool = True
    ) -> None:
        exists = self.exists(sync=sync)
        if exists and not exist_ok:
            raise ValueError(f"YT node {self} already exists.")
        if exists:
            return
        if sync and torch.distributed.is_initialized():
            torch.distributed.barrier()
        if (
            not sync
            or not torch.distributed.is_initialized()
            or torch.distributed.get_rank() == 0
        ):
            self._client.create(
                "map_node",
                self.path,
                recursive=parents,
                ignore_existing=parents,
                attributes=YTConfig.get_node_attributes(),
            )
        if sync and torch.distributed.is_initialized():
            torch.distributed.barrier()

    def exists(self, sync: bool = True) -> bool:
        if (
            not sync
            or not torch.distributed.is_initialized()
            or torch.distributed.get_rank() == 0
        ):
            exists = {"true": True, "false": False}[str(self._client.exists(self.path))]
        else:
            exists = None
        output_list: list[bool | None] = [exists]
        if sync and torch.distributed.is_initialized():
            torch.distributed.broadcast_object_list(output_list, src=0)
        return cast("list[bool]", output_list)[0]

    def unlink(self, missing_ok: bool = False) -> None:
        self._client.remove(self.path, force=missing_ok)

    def iterdir(self) -> Generator["YTPath"]:
        return (self.joinpath(name) for name in self._client.list(self.path))

    def rmtree(self, ignore_errors: bool = False) -> None:
        self._client.remove(self.path, recursive=True, force=ignore_errors)

    def get_attribute(self, attribute: str) -> Any:
        return self._client.get_attribute(self.path, attribute)

    def read_file(self) -> "ResponseStreamWithReadRow":
        return self._client.read_file(self.path)

    def write_file(self, stream: BinaryIO) -> None:
        self._client.write_file(self.path, stream=stream)

    @overload
    @contextlib.contextmanager
    def read_to_stream(
        self, mode: Literal["r"] = ...
    ) -> Generator[codecs.StreamReader, None, None]: ...

    @overload
    @contextlib.contextmanager
    def read_to_stream(
        self, mode: Literal["rb"] = ...
    ) -> Generator[io.BytesIO, None, None]: ...

    @contextlib.contextmanager
    def read_to_stream(
        self, mode: Literal["r", "rb"] = "r"
    ) -> Generator[codecs.StreamReader, None, None] | Generator[io.BytesIO, None, None]:
        with io.BytesIO() as stream:
            stream.write(self.read_file().read())
            stream.seek(0)
            if mode == "r":
                yield codecs.getreader("utf-8")(stream)
            else:
                yield stream

    @contextlib.contextmanager
    def read_to_temporary_file(self) -> Generator[str, None, None]:
        with tempfile.NamedTemporaryFile() as f:
            with self.read_to_stream("rb") as stream:
                f.write(stream.read())
            f.flush()
            yield f.name

    @contextlib.contextmanager
    def write_from_temporary_file(self) -> Generator[str, None, None]:
        with tempfile.NamedTemporaryFile() as f:
            yield f.name
            with open(f.name, "rb") as stream:
                self.write_file(stream)

    @overload
    @contextlib.contextmanager
    def write_from_stream(
        self, mode: Literal["w"]
    ) -> Generator[codecs.StreamWriter, None, None]: ...

    @overload
    @contextlib.contextmanager
    def write_from_stream(
        self, mode: Literal["wb"]
    ) -> Generator[io.BytesIO, None, None]: ...

    @contextlib.contextmanager
    def write_from_stream(
        self, mode: Literal["w", "wb"]
    ) -> Generator[codecs.StreamWriter, None, None] | Generator[io.BytesIO, None, None]:
        stream = NonClosingBytesIO()
        if mode == "w":
            yield codecs.getwriter("utf-8")(stream)
        else:
            yield stream
        stream.seek(0)
        self.write_file(stream)


@attrs.define(slots=False, frozen=True)
class YTTablePath(YTPath):
    path: str = attrs.field(kw_only=True)

    @path.validator
    def validate_path(self, attribute: "attrs.Attribute[str]", value: str) -> None:
        client = None
        if os.getenv("YDT_DISABLE_YT_PATH_CHECKS") != "1":
            from yt.wrapper import YtClient  # noqa: PLC0415

            client = YtClient(proxy=self.cluster)
        if client is not None and not bool(client.exists(self.clean_path)):
            raise ValueError(f"YT table with path {value} does not exist.")
        if client is not None and (
            (actual_node_type := client.get_attribute(self.clean_path, "type"))
            != "table"
        ):
            raise ValueError(
                f"YT node with path {value} is expected to be of type `table`"
                f', but is of type "{actual_node_type}".'
            )
        if self.start_index is not None:
            if self.start_index < 0:
                raise ValueError("Start index must be greater than or equal to 0.")
            if client is not None and (
                self.start_index > (row_count := client.row_count(self.clean_path)) - 1
            ):
                raise ValueError(
                    f"Start index ({self.start_index}) is greater than"
                    f" number of rows minus one ({row_count - 1}) for table {self}."
                )
        if self.end_index is not None:
            if self.end_index <= 0:
                raise ValueError("End index must be greater than 0.")
            if client is not None and self.end_index > (
                row_count := client.row_count(self.clean_path)
            ):
                raise ValueError(
                    f"End index ({self.end_index}) is greater than number of rows ({row_count}) for table {self}."
                )
        if (
            self.start_index is not None
            and self.end_index is not None
            and self.start_index >= self.end_index
        ):
            raise ValueError(
                f"Start index ({self.start_index}) is greater than or equal to"
                f" end index ({self.end_index}) for table {self}."
            )

    @property
    def _table_path(self) -> "TablePath":
        from yt.wrapper import TablePath  # noqa: PLC0415

        return TablePath(self.path)

    @property
    def clean_path(self) -> str:
        return str(self._table_path)

    @property
    def start_index(self) -> int | None:
        table_path = self._table_path
        if len(table_path.ranges) == 0:
            return None
        if len(table_path.ranges) > 1:
            raise ValueError(
                "Table {self} contains multiple ranges, which is not supported."
            )
        range, *_ = table_path.ranges
        return range["lower_limit"]["row_index"] if "lower_limit" in range else None

    @property
    def end_index(self) -> int | None:
        table_path = self._table_path
        if len(table_path.ranges) == 0:
            return None
        if len(table_path.ranges) > 1:
            raise ValueError(
                "Table {self} contains multiple ranges, which is not supported."
            )
        range, *_ = table_path.ranges
        return range["upper_limit"]["row_index"] if "upper_limit" in range else None

    def __len__(self) -> int:
        return self.row_count

    @functools.cached_property
    def row_count(self) -> int:
        config = self.resolved_config
        return int(
            self._client.get(
                f"{self.clean_path}/@row_count",
                read_from=(
                    "cache"
                    if config is not None and config.row_count_from_cache
                    else None
                ),
            )
        )

    def read_table(
        self, start_index: int, end_index: int
    ) -> "ResponseStreamWithReadRow":
        from yt.wrapper import TablePath, YsonFormat  # noqa: PLC0415

        return self._client.read_table(
            TablePath(self.clean_path, start_index=start_index, end_index=end_index),
            format=YsonFormat(encoding=None),
        )
