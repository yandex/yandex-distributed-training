import functools
import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import torch


class ReduceOp(Enum):
    AVG = "avg"
    SUM = "sum"
    MAX = "max"
    MIN = "min"
    ABSMAX = "absmax"


class Identity:
    def __call__(self, values: tuple[int | float, ...]) -> int | float:
        (value,) = values
        return value


class Ratio:
    def __call__(self, values: tuple[int | float, ...]) -> float:
        numerator, denominator = values
        return numerator / denominator if denominator != 0 else 0.0


class TransformOp(Enum):
    IDENTITY = "identity"
    RATIO = "ratio"

    @property
    def num_inputs(self) -> int:
        return _TRANSFORMS[self][0]

    def __call__(self, values: tuple[int | float, ...]) -> int | float:
        return _TRANSFORMS[self][1](values)


_TRANSFORMS: dict[
    TransformOp, tuple[int, Callable[[tuple[int | float, ...]], int | float]]
] = {
    TransformOp.IDENTITY: (1, Identity()),
    TransformOp.RATIO: (2, Ratio()),
}


@dataclass(frozen=True)
class Metric:
    name: str
    value: (
        int
        | float
        | Callable[[], int | float]
        | torch.Tensor
        | tuple[int | float | Callable[[], int | float] | torch.Tensor, ...]
    )
    reduce_op: ReduceOp = ReduceOp.AVG
    format_str: str | Callable[[int | float], str] | None = None
    short_name: str | None = None
    color: str = ""
    allow_non_finite: bool = False
    transform: Callable[[tuple[int | float, ...]], int | float] = TransformOp.IDENTITY

    def __post_init__(self) -> None:
        inputs = self.value if isinstance(self.value, tuple) else (self.value,)
        if not inputs:
            raise ValueError(f"Metric {self.name} requires at least one input.")
        if (
            isinstance(self.transform, TransformOp)
            and len(inputs) != self.transform.num_inputs
        ):
            raise ValueError(
                f"{self.name} requires {self.transform.num_inputs} inputs for {self.transform}."
            )
        for value in inputs:
            if isinstance(value, torch.Tensor) and value.device.type != "cpu":
                raise ValueError(
                    "Tensor values must be transferred to CPU before logging, "
                    f"but value of {self.name} is on {value.device} device."
                )

    @functools.cached_property
    def numeric_inputs(self) -> tuple[int | float, ...]:
        inputs = self.value if isinstance(self.value, tuple) else (self.value,)
        has_tensor = any(isinstance(value, torch.Tensor) for value in inputs)
        if has_tensor and torch.cuda.is_available():
            torch.cuda.synchronize()
        values: list[int | float] = []
        for value in inputs:
            assert not isinstance(value, str)
            if callable(value):
                values.append(value())
            elif isinstance(value, torch.Tensor):
                if not self.allow_non_finite and not torch.isfinite(value):
                    raise ValueError(f"Value of metric {self.name} is not finite.")
                values.append(value.item())
            else:
                values.append(value)
        return tuple(values)

    @functools.cached_property
    def numeric_value(self) -> int | float:
        value = self.transform(self.numeric_inputs)
        if not self.allow_non_finite and not math.isfinite(value):
            raise ValueError(f"Value of metric {self.name} is not finite.")
        return value

    @functools.cached_property
    def str_value(self) -> str:
        if self.format_str is None:
            return str(self.numeric_value)
        if isinstance(self.format_str, str):
            return self.format_str.format(self.numeric_value)
        if callable(self.format_str):
            return self.format_str(self.numeric_value)
