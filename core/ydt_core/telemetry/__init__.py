from abc import ABC, abstractmethod
from enum import Enum, auto
from pathlib import Path
from typing import Annotated, Any, ClassVar, Protocol

import attrs

from ydt_core.registry import ConfigRegistry


class Event(Enum):
    RUN = auto()
    MODEL_CREATION = auto()
    MODEL_INITIALIZATION = auto()
    CHECKPOINT_LOADING = auto()
    CHECKPOINT_SAVING = auto()
    TRAIN = auto()
    ITERATION = auto()
    EVAL = auto()


class EventLogger(Protocol):
    """Checkpoint callbacks can run asynchronously on a background thread."""

    def start(self, event: Event, **kwargs: Any) -> None: ...
    def finish(self, event: Event, **kwargs: Any) -> None: ...
    def log_urls(self, urls: list[str]) -> None: ...
    def publish_logs(self, path: Path) -> None: ...


class NoopEventLogger:
    def start(self, event: Event, **kwargs: Any) -> None:
        pass

    def finish(self, event: Event, **kwargs: Any) -> None:
        pass

    def log_urls(self, urls: list[str]) -> None:
        pass

    def publish_logs(self, path: Path) -> None:
        pass


@attrs.define(slots=False)
class EventLoggerConfig(ABC):
    type: ClassVar[str]

    @abstractmethod
    def build_logger(self) -> EventLogger: ...


event_logger_registry = ConfigRegistry[EventLoggerConfig](
    EventLoggerConfig,  # type: ignore[type-abstract]
    entry_point_group="ydt.telemetry",
)
type EventLoggerConfigRegistry = Annotated[
    EventLoggerConfig, event_logger_registry.tyro_arg()
]
type OptionalEventLoggerConfig = Annotated[
    EventLoggerConfigRegistry | None, event_logger_registry.tyro_arg(optional=True)
]
event_logger_registry.configure(EventLoggerConfigRegistry)
