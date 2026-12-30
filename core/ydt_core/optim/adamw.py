from typing import Any, ClassVar, Literal

import attrs
import torch

from ._base import OptimizerConfigBase


@attrs.define(slots=False)
class AdamWConfig(OptimizerConfigBase[torch.optim.AdamW]):
    """Configuration class for building an :class:`torch.optim.AdamW` optimizer."""

    type: ClassVar = "AdamW"
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    implementation: Literal["for-loop", "foreach", "fused"] = "fused"
    """
    Specify which optimizer implementation to use:
    - 'fused': Use fused implementation (CUDA only) for best performance.
    - 'foreach': Use some horizontal fusion of tensors for better performance.
    - 'for-loop': Use the default implementation for the optimizer (slowest).
    - more info: https://pytorch.org/docs/stable/optim.html
    """

    @property
    def fused(self) -> bool:
        return self.implementation == "fused"

    @property
    def foreach(self) -> bool:
        return self.implementation == "foreach"

    def _build_optimizer_from_param_groups(
        self, param_groups: list[dict[str, Any]]
    ) -> torch.optim.AdamW:
        return torch.optim.AdamW(
            param_groups,
            lr=self.lr,
            betas=self.betas,
            eps=self.eps,
            weight_decay=self.weight_decay,
            foreach=self.foreach,
            fused=self.fused,
        )
