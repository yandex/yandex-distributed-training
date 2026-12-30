import logging
from typing import Any, ClassVar

import attrs

from ydt_core.logging.metrics.color import color
from ydt_core.logging.metrics.metric import Metric

from ._base import LoggerConfigBase, LoggerProtocol, PublishLogs

logger = logging.getLogger(__name__)


@attrs.define(slots=False)
class StdoutLoggerConfig(LoggerConfigBase["StdoutLogger"]):
    type: ClassVar[str] = "stdout"

    def build_logger(
        self,
        parameters: dict[str, Any] | None = None,
        *,
        publish_logs: PublishLogs | None = None,
    ) -> "StdoutLogger":
        return StdoutLogger()


class StdoutLogger(LoggerProtocol):
    def __init__(self) -> None:
        logger.info("Stdout logging enabled.")

    def log(self, metrics: list[Metric], step: int) -> None:
        fields = [
            f"{metric.color}{metric.short_name}: {metric.str_value}{color.reset}"
            for metric in metrics
            if metric.short_name is not None
        ]
        if fields:
            logger.info("  ".join([f"{color.red}step: {step:2}{color.reset}", *fields]))
