from typing import Annotated

from ._base import LoggerConfigBase, LoggerProtocol, PublishLogs, logger_registry
from .stdout import StdoutLoggerConfig
from .tensorboard import TensorBoardLoggerConfig
from .wandb import WandbLoggerConfig

logger_registry.register(StdoutLoggerConfig)
logger_registry.register(TensorBoardLoggerConfig)
logger_registry.register(WandbLoggerConfig)

type LoggerConfig = Annotated[
    LoggerConfigBase[LoggerProtocol],
    logger_registry.tyro_arg(),
]

logger_registry.configure(LoggerConfig)

__all__ = [
    "LoggerConfig",
    "LoggerConfigBase",
    "LoggerProtocol",
    "PublishLogs",
    "logger_registry",
]
