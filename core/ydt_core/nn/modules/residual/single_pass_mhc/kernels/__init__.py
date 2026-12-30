"""mHC kernel adapters and precision helpers; see LICENSE."""

from collections.abc import Callable
from typing import cast

import torch


def autocast[**P, R](
    device_type: str,
    *,
    dtype: torch.dtype | None = None,
    enabled: bool = True,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Return torch.autocast as a decorator preserving the function's type."""
    return cast(
        "Callable[[Callable[P, R]], Callable[P, R]]",
        torch.autocast(device_type=device_type, dtype=dtype, enabled=enabled),
    )
