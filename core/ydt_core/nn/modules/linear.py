from collections.abc import Callable

import torch
from torch import nn


class LinearWithResetParameters(nn.Linear):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        reset_parameters_fn: Callable[[nn.Linear], None] | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        self._reset_parameters_fn = reset_parameters_fn
        super().__init__(
            in_features,
            out_features,
            bias=bias,
            device=device,
            dtype=dtype,
        )

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self._reset_parameters_fn is None:
            super().reset_parameters()
        else:
            self._reset_parameters_fn(self)


__all__ = ["LinearWithResetParameters"]
