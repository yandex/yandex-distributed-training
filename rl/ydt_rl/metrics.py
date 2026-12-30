from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator


class Metrics:
    """Samples per name, bounded by default. The consumer chooses when to flush and how to aggregate."""

    def __init__(self, max_size: int | None = 1024) -> None:
        if max_size is not None and max_size < 1:
            raise ValueError("max_size must be positive")
        self._max_size = max_size
        self._values: dict[str, deque[float]] = {}

    def record(self, name: str, value: float) -> None:
        if name not in self._values:
            self._values[name] = deque(maxlen=self._max_size)
        self._values[name].append(float(value))

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        start = perf_counter()
        try:
            yield
        finally:
            self.record(name, perf_counter() - start)

    def flush(self) -> dict[str, list[float]]:
        values, self._values = self._values, {}
        return {name: list(samples) for name, samples in values.items()}
