from typing import TYPE_CHECKING, Any, ClassVar, Literal

import attrs

from ._base import OptimizerConfigBase

if TYPE_CHECKING:
    from adan import Adan


@attrs.define(slots=False)
class AdanConfig(OptimizerConfigBase["Adan"]):
    """Configuration class for building an :class:`Adan` optimizer."""

    type: ClassVar = "Adan"
    betas: tuple[float, float, float] = (0.98, 0.92, 0.99)
    eps: float = 1e-8
    implementation: Literal["for-loop", "foreach"] = "foreach"
    """
    Specify which optimizer implementation to use:
    - 'foreach': Use some horizontal fusion of tensors for better performance.
    - 'for-loop': Use the default implementation for the optimizer (slowest).
    - more info: https://pytorch.org/docs/stable/optim.html
    """

    @property
    def foreach(self) -> bool:
        return self.implementation == "foreach"

    def _build_optimizer_from_param_groups(
        self, param_groups: list[dict[str, Any]]
    ) -> "Adan":
        try:
            from adan import Adan  # noqa: PLC0415
        except ModuleNotFoundError as error:
            if error.name != "adan":
                raise
            raise ModuleNotFoundError(
                "AdanConfig requires the `adan` module."
            ) from error
        return Adan(
            param_groups,
            lr=self.lr,
            betas=self.betas,
            eps=self.eps,
            weight_decay=self.weight_decay,
            foreach=self.foreach,
            fused=False,
        )
