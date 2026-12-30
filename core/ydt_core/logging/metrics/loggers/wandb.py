import logging
import pathlib
import uuid
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import attrs
import torch
import tyro
from torch.distributed.checkpoint.stateful import Stateful

from ydt_core.logging.metrics.metric import Metric

from ._base import LoggerConfigBase, LoggerProtocol, PublishLogs

if TYPE_CHECKING:
    from wandb.sdk.wandb_run import Run

logger = logging.getLogger(__name__)


@attrs.define(slots=False)
class WandbLoggerConfig(LoggerConfigBase["WandbLogger"]):
    type: ClassVar[str] = "wandb"
    project: str = tyro.MISSING
    entity: str | None = None
    group: str | None = None
    run_name: str | None = None
    mode: Literal["online", "offline", "disabled"] | None = None
    dir: pathlib.Path | None = None

    def build_logger(
        self,
        parameters: dict[str, Any] | None = None,
        *,
        publish_logs: PublishLogs | None = None,
    ) -> "WandbLogger":
        return WandbLogger(self, parameters=parameters)


class WandbLogger(Stateful, LoggerProtocol):
    def __init__(
        self, config: WandbLoggerConfig, parameters: dict[str, Any] | None = None
    ):
        self.config = config
        self.parameters = parameters
        self.run: Run | None = None
        self._run_id: str | None = None
        self._group = config.group
        self._project = config.project
        self._entity = config.entity
        self._closed = False

    def start(self) -> None:
        import wandb  # noqa: PLC0415

        if self.run is not None:
            return

        distributed = self.config.all_ranks and torch.distributed.is_initialized()
        name = self.config.run_name
        if distributed:
            rank = torch.distributed.get_rank()
            if self._run_id is None:
                ids = [uuid.uuid4().hex if rank == 0 else None]
                torch.distributed.broadcast_object_list(ids, src=0)
                self._run_id = f"{ids[0]}-rank-{rank}"
                if self._group is None:
                    self._group = ids[0]
            name = f"{name or self._group or 'run'}-rank-{rank}"
        elif self._run_id is None:
            self._run_id = uuid.uuid4().hex

        self.run = wandb.init(
            project=self._project,
            entity=self._entity,
            group=self._group,
            name=name,
            id=self._run_id,
            config=self.parameters,
            mode=self.config.mode,
            dir=self.config.dir,
            resume="allow",
            reinit="create_new",
        )
        self._project = self.run.project
        self._entity = self.run.entity
        # W&B's internal step is monotonic; a checkpoint may rewind training.
        self.run.define_metric("trainer/step")
        self.run.define_metric("*", step_metric="trainer/step")
        logger.info(f"W&B logging enabled: {self.run.url or self.run.dir}")

    def get_url(self) -> str | None:
        return self.run.url if self.run is not None else None

    def log(self, metrics: list[Metric], step: int) -> None:
        assert self.run is not None
        if metrics:
            self.run.log(
                {
                    **{metric.name: metric.numeric_value for metric in metrics},
                    "trainer/step": step,
                }
            )

    def state_dict(self) -> dict[str, Any]:
        return {
            "run_id": self._run_id,
            "group": self._group,
            "project": self._project,
            "entity": self._entity,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if self.run is not None:
            raise RuntimeError("Load W&B state before starting the logger.")
        self._run_id = state_dict["run_id"]
        self._group = state_dict["group"]
        self._project = state_dict["project"]
        self._entity = state_dict["entity"]

    def finish(self) -> None:
        if self.run is not None and not self._closed:
            self.run.finish()
            self._closed = True

    def close(self) -> None:
        # Interrupted sessions must also drain the SDK's asynchronous log queue.
        self.finish()
