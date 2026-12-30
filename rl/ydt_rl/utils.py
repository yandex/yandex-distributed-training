from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

    import torch


@contextmanager
def policy_mode(model: torch.nn.Module, *, training: bool) -> Iterator[None]:
    """Temporarily select the model mode."""
    previous = model.training
    model.train(training)
    try:
        yield
    finally:
        model.train(previous)


__all__ = ["policy_mode"]
