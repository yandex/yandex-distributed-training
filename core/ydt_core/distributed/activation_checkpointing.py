import logging
from typing import Protocol, Self, cast, runtime_checkable

import attrs
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    ActivationWrapper,
)

logger = logging.getLogger(__name__)


def unwrap_module[ModuleT: nn.Module](module: ModuleT) -> ModuleT:
    if isinstance(module, ActivationWrapper):
        return cast("ModuleT", module._checkpoint_wrapped_module)
    return module


@runtime_checkable
class ActivationCheckpointingProtocol(Protocol):
    def apply_activation_checkpointing(
        self, config: "ActivationCheckpointingConfig"
    ) -> Self: ...


@attrs.define(slots=False)
class ActivationCheckpointingConfig:
    skip_last_n_blocks: int = attrs.field(default=0, validator=attrs.validators.ge(0))
    """Leave the last N transformer blocks uncheckpointed.
    Count decoder blocks first, then encoder blocks; adapters are excluded.
    MTP is controlled separately."""

    skip_mtp: bool = False
    """Leave the entire MTP head uncheckpointed."""

    def apply(self, model: nn.Module) -> None:
        assert isinstance(model, ActivationCheckpointingProtocol)
        model.apply_activation_checkpointing(self)
        logger.info("Applied activation checkpointing to the model.")
