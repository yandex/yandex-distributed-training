from collections import defaultdict
from dataclasses import replace
from typing import Any

import attrs
import torch
from torch.distributed.checkpoint.stateful import Stateful

from ydt_core.device import device_type
from ydt_core.telemetry import EventLogger, NoopEventLogger

from .loggers import LoggerConfig
from .loggers.stdout import StdoutLoggerConfig
from .metric import Metric, ReduceOp


def _with_default_stdout(loggers: list[LoggerConfig]) -> list[LoggerConfig]:
    if not loggers or any(isinstance(cfg, StdoutLoggerConfig) for cfg in loggers):
        return loggers
    # Append so explicit CLI and checkpoint indices survive a config round trip.
    return [*loggers, StdoutLoggerConfig()]


@attrs.define(slots=False)
class MetricsProcessorConfig:
    loggers: list[LoggerConfig] = attrs.field(
        factory=lambda: [StdoutLoggerConfig()], converter=_with_default_stdout
    )
    flush_freq: int = 10
    reduce_metrics: bool = True
    model_metrics_freq: int = 10
    allow_non_finite: bool = False

    def build_metrics_processor(
        self,
        parameters: dict[str, Any] | None = None,
        reduce_process_group: torch.distributed.ProcessGroup | None = None,
        event_logger: EventLogger | None = None,
    ) -> "MetricsProcessor":
        return MetricsProcessor(
            self,
            parameters=parameters,
            reduce_process_group=reduce_process_group,
            event_logger=event_logger,
        )


_REDUCE_OP_TO_DIST_REDUCE_OP: dict[ReduceOp, torch.distributed.ReduceOp.RedOpType] = {
    ReduceOp.AVG: torch.distributed.ReduceOp.AVG,
    ReduceOp.SUM: torch.distributed.ReduceOp.SUM,
    ReduceOp.MAX: torch.distributed.ReduceOp.MAX,
    ReduceOp.MIN: torch.distributed.ReduceOp.MIN,
    ReduceOp.ABSMAX: torch.distributed.ReduceOp.MAX,
}


class MetricsProcessor(Stateful):
    """Reduce and dispatch accumulated metrics to the configured loggers."""

    def __init__(
        self,
        config: MetricsProcessorConfig,
        parameters: dict[str, Any] | None = None,
        reduce_process_group: torch.distributed.ProcessGroup | None = None,
        event_logger: EventLogger | None = None,
    ):
        self.config = config
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        self._event_logger = (
            event_logger if event_logger is not None else NoopEventLogger()
        )
        self.loggers = [
            logger.build_logger(
                parameters=parameters, publish_logs=self._event_logger.publish_logs
            )
            for logger in config.loggers
            if rank == 0 or logger.all_ranks
        ]
        self.reduce_process_group = reduce_process_group
        self._started = False
        self._step_to_metrics: dict[int, list[Metric]] = defaultdict(list)

    def log(self, metrics: list[Metric], step: int) -> None:
        self._step_to_metrics[step].extend(metrics)

    def should_flush(self, step: int) -> bool:
        return step % self.config.flush_freq == 0

    def flush(self) -> None:
        if self.config.reduce_metrics and torch.distributed.is_initialized():
            step_to_metrics = _reduce_metrics(
                self._step_to_metrics, process_group=self.reduce_process_group
            )
        else:
            step_to_metrics = self._step_to_metrics
        for step, metrics in step_to_metrics.items():
            for logger_ in self.loggers:
                logger_.log(metrics, step=step)
        self._step_to_metrics.clear()

    def finish(self) -> None:
        self.flush()
        for logger_ in self.loggers:
            logger_.finish()

    def state_dict(self) -> dict[str, Any]:
        return {
            str(idx): logger.state_dict()
            for idx, logger in enumerate(self.loggers)
            if isinstance(logger, Stateful)
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        for idx, logger in enumerate(self.loggers):
            if not isinstance(logger, Stateful):
                continue
            logger.load_state_dict(state_dict[str(idx)])

    def get_urls(self) -> list[str]:
        """Return the available run URLs in logger order on this rank."""
        return [url for logger in self.loggers if (url := logger.get_url()) is not None]

    def start(self) -> None:
        """This should be called after load_state_dict happened, to initialize loggers."""
        if self._started:
            return
        for logger in self.loggers:
            logger.start()
        self._event_logger.log_urls(self.get_urls())
        self._started = True

    def close(self) -> None:
        for logger_ in self.loggers:
            logger_.close()


def _reduce_metrics(
    step_to_metrics: dict[int, list[Metric]],
    *,
    process_group: torch.distributed.ProcessGroup | None = None,
) -> dict[int, list[Metric]]:
    inputs: dict[ReduceOp, list[int | float]] = defaultdict(list)
    for metrics in step_to_metrics.values():
        assert len(metrics) == len({metric.name for metric in metrics})
        for metric in metrics:
            inputs[metric.reduce_op].extend(metric.numeric_inputs)

    reduced = {}
    for reduce_op, numbers in inputs.items():
        values = torch.tensor(numbers, dtype=torch.float64, device=device_type)
        torch.distributed.all_reduce(
            values, op=_REDUCE_OP_TO_DIST_REDUCE_OP[reduce_op], group=process_group
        )
        reduced[reduce_op] = iter(values.to("cpu", non_blocking=True))

    result: dict[int, list[Metric]] = {}
    for step, metrics in step_to_metrics.items():
        result[step] = []
        for metric in metrics:
            items = reduced[metric.reduce_op]
            value = (
                tuple(next(items) for _ in metric.value)
                if isinstance(metric.value, tuple)
                else next(items)
            )
            result[step].append(replace(metric, value=value))
    return result
