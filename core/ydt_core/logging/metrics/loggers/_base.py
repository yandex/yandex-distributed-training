import abc
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, Generic, Protocol, TypeVar

import attrs

from ydt_core.logging.metrics.metric import Metric
from ydt_core.registry import ConfigRegistry

type PublishLogs = Callable[[Path], None]


class LoggerProtocol(Protocol):
    def start(self) -> None:
        return

    def get_url(self) -> str | None:
        return None

    def log(self, metrics: list[Metric], step: int) -> None: ...

    def finish(self) -> None:
        return

    def close(self) -> None:
        return


LoggerT_co = TypeVar("LoggerT_co", bound=LoggerProtocol, covariant=True)


@attrs.define(slots=False)
class LoggerConfigBase(abc.ABC, Generic[LoggerT_co]):  # noqa: UP046
    type: ClassVar[str]

    all_ranks: bool = False

    @abc.abstractmethod
    def build_logger(
        self,
        parameters: dict[str, Any] | None = None,
        *,
        publish_logs: PublishLogs | None = None,
    ) -> LoggerT_co: ...


logger_registry = ConfigRegistry[LoggerConfigBase[LoggerProtocol]](
    LoggerConfigBase,  # type: ignore[type-abstract]
    entry_point_group="ydt.loggers",
)
