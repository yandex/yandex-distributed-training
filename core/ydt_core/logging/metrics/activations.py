import contextlib
from collections import defaultdict
from collections.abc import Generator
from typing import Any, Protocol

import torch

from ydt_core.distributed.activation_checkpointing import unwrap_module

from .metric import Metric, ReduceOp, TransformOp


class ReduceOperatorProtocol(Protocol):
    def __call__(
        self, input: torch.Tensor, /, *, dim: int | None = None
    ) -> torch.Tensor: ...


def _avg(input: torch.Tensor, dim: int | None = None) -> torch.Tensor:
    return input.mean(dim=dim)


def _sum(input: torch.Tensor, dim: int | None = None) -> torch.Tensor:
    if input.dtype in (torch.float16, torch.bfloat16):
        return input.sum(dim=dim, dtype=torch.float32)
    return input.sum(dim=dim)


def _max(input: torch.Tensor, dim: int | None = None) -> torch.Tensor:
    return input.amax(dim=dim if dim is not None else ())


def _min(input: torch.Tensor, dim: int | None = None) -> torch.Tensor:
    return input.amin(dim=dim if dim is not None else ())


def _absmax(input: torch.Tensor, dim: int | None = None) -> torch.Tensor:
    reduce_dim = dim if dim is not None else ()
    minimum = input.amin(dim=reduce_dim)
    maximum = input.amax(dim=reduce_dim)
    return torch.maximum(minimum.abs(), maximum.abs())


_REDUCE_OP_TO_OPERATOR: dict[ReduceOp, ReduceOperatorProtocol] = {
    ReduceOp.AVG: _avg,
    ReduceOp.SUM: _sum,
    ReduceOp.MAX: _max,
    ReduceOp.MIN: _min,
    ReduceOp.ABSMAX: _absmax,
}

_REDUCE_OP_TO_TAG: dict[ReduceOp, "str"] = {
    ReduceOp.AVG: "avg",
    ReduceOp.SUM: "sum",
    ReduceOp.MAX: "max",
    ReduceOp.MIN: "min",
    ReduceOp.ABSMAX: "absmax",
}


class ActivationStatsMixin(torch.nn.Module):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._activation_stats: dict[
            str, tuple[list[torch.Tensor], ReduceOp, TransformOp]
        ] = {}
        self._activation_stats_enabled = False

    @property
    def activation_stats_enabled(self) -> bool:
        return self._activation_stats_enabled

    def save_activation_stat(
        self,
        name: str,
        value: torch.Tensor | tuple[torch.Tensor, ...],
        reduce_op: ReduceOp,
        *,
        transform: TransformOp = TransformOp.IDENTITY,
    ) -> None:
        """Reduce each input independently before applying the transform in Metric."""
        if not self._activation_stats_enabled:
            return
        if transform is TransformOp.IDENTITY:
            name = f"{name}/{_REDUCE_OP_TO_TAG[reduce_op]}"
        reduce = _REDUCE_OP_TO_OPERATOR[reduce_op]
        inputs = value if isinstance(value, tuple) else (value,)
        if len(inputs) != transform.num_inputs:
            raise ValueError(
                f"{name} requires {transform.num_inputs} inputs for {transform}."
            )
        if len(inputs) == 1:
            reduced = reduce(inputs[0].detach())
        else:
            # Keep integer counts precise even when the loss is in BF16.
            reduced = torch.stack([reduce(item.detach()).double() for item in inputs])
        values, current_reduce_op, current_transform = (
            self._activation_stats.setdefault(name, ([], reduce_op, transform))
        )
        if reduce_op != current_reduce_op:
            raise AssertionError(
                f"Provided reduce op ({reduce_op}) doesn't match current"
                f" reduce op {current_reduce_op} for {name}."
            )
        if transform != current_transform:
            raise ValueError(f"Inconsistent transform for {name}.")
        values.append(reduced)

    def get_activation_stats(
        self,
    ) -> dict[str, tuple[list[torch.Tensor], ReduceOp, TransformOp]]:
        return {
            **self._activation_stats,
            **{
                f"{child_name.replace('.', '/')}/{tag}": stat
                for child_name, child in self.named_children()
                if isinstance(
                    unwrapped_child := unwrap_module(child), ActivationStatsMixin
                )
                for tag, stat in unwrapped_child.get_activation_stats().items()
            },
        }

    def get_reduced_activation_stats(
        self,
    ) -> dict[str, tuple[torch.Tensor, ReduceOp, TransformOp]]:
        return _reduce_values(self.get_activation_stats())

    def reset_activation_stats(self) -> None:
        self._activation_stats.clear()
        for child in self.children():
            if not isinstance(child := unwrap_module(child), ActivationStatsMixin):
                continue
            child.reset_activation_stats()

    def get_activation_stat_metrics(
        self, allow_non_finite: bool = False
    ) -> list[Metric]:
        stats = self.get_reduced_activation_stats()
        return [
            Metric(
                tag,
                value if transform.num_inputs == 1 else value.unbind(),
                reduce_op,
                allow_non_finite=allow_non_finite,
                transform=transform,
            )
            for tag, (value, reduce_op, transform) in stats.items()
        ]

    @contextlib.contextmanager
    def enable_activation_stats(
        self, enable: bool = True
    ) -> Generator[None, None, None]:
        enabled = self._activation_stats_enabled
        self._activation_stats_enabled = enable
        with contextlib.ExitStack() as stack:
            for child in self.children():
                if not isinstance(child := unwrap_module(child), ActivationStatsMixin):
                    continue
                stack.enter_context(child.enable_activation_stats(enable))
            yield
        self._activation_stats_enabled = enabled


def _reduce_values(
    stats: dict[str, tuple[list[torch.Tensor], ReduceOp, TransformOp]],
) -> dict[str, tuple[torch.Tensor, ReduceOp, TransformOp]]:
    groups: dict[
        tuple[ReduceOp, TransformOp, tuple[torch.dtype, ...]],
        dict[str, list[torch.Tensor]],
    ] = defaultdict(dict)
    for tag, (values, reduce_op, transform) in stats.items():
        dtypes = tuple(value.dtype for value in values)
        groups[reduce_op, transform, dtypes][tag] = values
    reduced = {}
    for (reduce_op, transform, dtypes), tag_to_values in groups.items():
        stacked = torch.stack(
            [value for values in tag_to_values.values() for value in values]
        )
        reduced_values = _REDUCE_OP_TO_OPERATOR[reduce_op](
            stacked.view(len(tag_to_values), len(dtypes), *stacked.shape[1:]), dim=1
        ).to("cpu", non_blocking=True)
        for tag, value in zip(tag_to_values, reduced_values, strict=True):
            reduced[tag] = (value, reduce_op, transform)
    return {tag: reduced[tag] for tag in stats}
