# flake8: noqa: F722
from abc import abstractmethod
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any, Protocol, Self, cast

import torch
from beartype import beartype
from jaxtyping import Bool, Float, Int, jaxtyped

from ydt_core.data.sample_cursor import LMSampleSplitCursor

if TYPE_CHECKING:
    from ydt_core.data.sample_cursor import SampleSplitCursor


class Sample(Protocol):
    @property
    def size(self) -> int: ...

    @abstractmethod
    def split_cursor(self) -> "SampleSplitCursor[Self]": ...

    def split(self, size: int) -> tuple[Self, Self]:
        cursor = self.split_cursor()
        return cursor.pop(size), cursor.remainder()

    @property
    def source_index(self) -> int | None: ...
    @property
    def source_tags(self) -> list[str] | None: ...
    @property
    def labels(self) -> Any | None: ...
    @property
    def target_size(self) -> int: ...
    @property
    def masked_target_size(self) -> int: ...


@jaxtyped(typechecker=beartype)
@dataclass(frozen=True)
class LMSample(Sample):
    """Represents a text sample."""

    input_ids: Int[torch.Tensor, " t"]
    position_indices: Int[torch.Tensor, " t"]
    labels: Int[torch.Tensor, " t"] | None = None
    loss_mask: Bool[torch.Tensor, " t"] | None = None
    per_token_loss_weights: Float[torch.Tensor, " t"] | None = None
    bos_id: int | None = None
    index: int = field(kw_only=True)
    source_index: int | None = None
    source_tags: list[str] | None = None

    @cached_property
    def size(self) -> int:
        return len(self.input_ids)

    @cached_property
    def target_size(self) -> int:
        assert self.labels is not None
        return len(self.labels)

    @cached_property
    def masked_target_size(self) -> int:
        return (
            cast("int", self.loss_mask.sum().item())
            if self.loss_mask is not None
            else self.target_size
        )

    def split_cursor(self) -> "SampleSplitCursor[Self]":
        return LMSampleSplitCursor(self)
