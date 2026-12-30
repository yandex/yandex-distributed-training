from typing import Any, ClassVar, Literal

import attrs
import torch

from ._base import OptimizerConfigBase


@attrs.define(slots=False)
class SGDConfig(OptimizerConfigBase[torch.optim.SGD]):
    """Configuration for :class:`torch.optim.SGD`."""

    type: ClassVar = "SGD"
    momentum: float = 0.0
    dampening: float = 0.0
    nesterov: bool = False
    implementation: Literal["for-loop", "foreach", "fused"] = "foreach"
    """Fused SGD requires unsharded parameters. YaFSDP supports foreach with zero weight decay."""

    def _build_optimizer_from_param_groups(
        self, param_groups: list[dict[str, Any]]
    ) -> torch.optim.SGD:
        return torch.optim.SGD(
            param_groups,
            lr=self.lr,
            momentum=self.momentum,
            dampening=self.dampening,
            weight_decay=self.weight_decay,
            nesterov=self.nesterov,
            foreach=self.implementation == "foreach",
            fused=self.implementation == "fused",
        )
