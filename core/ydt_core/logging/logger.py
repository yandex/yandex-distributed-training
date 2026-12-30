# adopted from https://github.com/pytorch/torchtitan/blob/main/torchtitan/tools/logging.py
import functools
import logging
import os
import sys
from typing import Any

logger = logging.getLogger()


class RankAdder(logging.Filter):
    def filter(self, record: Any) -> bool:
        record.rank = int(os.getenv("RANK", os.getenv("OMPI_COMM_WORLD_RANK", "0")))
        return True


@functools.cache
def log_once(loglevel: int, message: str, *args: Any, **kwargs: Any) -> None:
    """Log the message only once per unique (loglevel, message, args, kwargs).

    Similar to `torch._logging.warning_once` but supports any log level.
    """
    logger.log(loglevel, message, *args, **kwargs)


class MaxLevelFilter(logging.Filter):
    def __init__(self, max_level: int):
        super().__init__()
        self.max_level = max_level

    def filter(self, record: Any) -> bool:
        assert isinstance(record.levelno, int)
        return record.levelno <= self.max_level


def init_logger() -> None:
    level = getattr(logging, os.getenv("YDT_LOG_LEVEL", "INFO").upper())
    logger.setLevel(level)

    formatter = logging.Formatter(
        "[ydt-core][rank%(rank)s] %(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    stderr_ch = logging.StreamHandler(sys.stderr)
    stderr_ch.setLevel(logging.WARNING)
    stderr_ch.addFilter(RankAdder())
    stderr_ch.setFormatter(formatter)
    logger.addHandler(stderr_ch)

    stdout_ch = logging.StreamHandler(sys.stdout)
    stdout_ch.setLevel(logging.NOTSET)
    stdout_ch.addFilter(RankAdder())
    stdout_ch.addFilter(MaxLevelFilter(logging.INFO))
    stdout_ch.setFormatter(formatter)
    logger.addHandler(stdout_ch)

    # suppress verbose torch.profiler logging
    os.environ["KINETO_LOG_LEVEL"] = "5"
