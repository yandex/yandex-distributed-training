import logging
import os
import pathlib
import tarfile
import tempfile
import time
from typing import Any, ClassVar

import attrs
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from ydt_core.logging.metrics.metric import Metric
from ydt_core.yt import YTPath

from ._base import LoggerConfigBase, LoggerProtocol, PublishLogs

logger = logging.getLogger(__name__)


@attrs.define(slots=False)
class TensorBoardLoggerConfig(LoggerConfigBase["TensorBoardLogger"]):
    type: ClassVar[str] = "tensorboard"
    path: pathlib.Path | YTPath = tyro.constructors.MISSING_NONPROP
    upload_freq: int = 50

    def build_logger(
        self,
        parameters: dict[str, Any] | None = None,
        *,
        publish_logs: PublishLogs | None = None,
    ) -> "TensorBoardLogger":
        return TensorBoardLogger(self, publish_logs=publish_logs)


class TensorBoardLogger(LoggerProtocol):
    _local_path: tempfile.TemporaryDirectory[str]

    def __init__(
        self,
        config: TensorBoardLoggerConfig,
        *,
        publish_logs: PublishLogs | None = None,
    ):
        self.config = config
        self._publish_logs = publish_logs

        per_rank = config.all_ranks and torch.distributed.is_initialized()
        self.config.path.mkdir(
            exist_ok=True,
            **({"sync": per_rank} if isinstance(self.config.path, YTPath) else {}),
        )
        if per_rank:
            path = self.config.path.joinpath(f"rank-{torch.distributed.get_rank()}")
            path.mkdir(
                exist_ok=True,
                **({"sync": False} if isinstance(path, YTPath) else {}),
            )
        else:
            path = self.config.path
        if isinstance(path, YTPath):
            path = path.joinpath("logs.tar.gz")
        self._path = path

        if isinstance(path, YTPath):
            self._local_path = local_path = tempfile.TemporaryDirectory()
            writer_path = local_path.name
            if path.exists(sync=False):
                begin = time.monotonic()
                logger.info(f"Loading tensorboard logs from {path}.")
                with path.read_to_stream("rb") as f:
                    with tarfile.open(fileobj=f) as tar:
                        tar.extractall(writer_path)
                logger.info(
                    f"Finished loading tensorboard logs in {time.monotonic() - begin:.2f} seconds."
                )
        else:
            writer_path = str(path)

        self._writer = SummaryWriter(writer_path, max_queue=1000)
        logger.info(f"TensorBoard logging enabled. Logs will be saved to {path}.")

    def log(self, metrics: list[Metric], step: int) -> None:
        for metric in metrics:
            self._writer.add_scalar(metric.name, metric.numeric_value, step)
        if step % self.config.upload_freq == 0:
            self.upload_logs()

    def upload_logs(self) -> None:
        if not isinstance(self._path, YTPath):
            return
        begin = time.monotonic()
        logger.info(f"Uploading tensorboard logs to {self._path}.")
        with self._path.write_from_temporary_file() as fs_path:
            with tarfile.open(fs_path, "w:gz") as tar:
                for filename in os.listdir(self._local_path.name):
                    tar.add(
                        os.path.join(self._local_path.name, filename),
                        arcname=filename,
                    )
        logger.info(
            f"Finished uploading tensorboard logs in {time.monotonic() - begin:.2f} seconds."
        )

    def close(self) -> None:
        try:
            self._writer.close()
            self.upload_logs()
            if self._publish_logs is not None:
                self._publish_logs(pathlib.Path(self._writer.log_dir))
        finally:
            if isinstance(self._path, YTPath):
                self._local_path.cleanup()
