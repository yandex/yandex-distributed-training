from typing import Annotated

from ._base import (
    CheckpointManagerConfigBase,
    CheckpointManagerProtocol,
    checkpoint_registry,
)
from .manager import CheckpointManagerConfig

checkpoint_registry.register(CheckpointManagerConfig, default=True)

type CheckpointManagerConfigRegistry = Annotated[
    CheckpointManagerConfigBase[CheckpointManagerProtocol],
    checkpoint_registry.tyro_arg(),
]
type OptionalCheckpointManagerConfig = Annotated[
    CheckpointManagerConfigRegistry | None, checkpoint_registry.tyro_arg(optional=True)
]

checkpoint_registry.configure(CheckpointManagerConfigRegistry)

__all__ = [
    "CheckpointManagerConfigBase",
    "CheckpointManagerConfigRegistry",
    "CheckpointManagerProtocol",
    "OptionalCheckpointManagerConfig",
    "checkpoint_registry",
]
