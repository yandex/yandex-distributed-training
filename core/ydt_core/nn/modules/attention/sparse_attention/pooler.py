# flake8: noqa: F722
"""Parameter-free pooling of projected packed tokens."""

import abc
from dataclasses import dataclass
from typing import ClassVar, cast

import attrs
import torch
from beartype import beartype
from jaxtyping import Float, Int, Int32
from torch import Tensor

from ydt_core.data.batch import SequenceData
from ydt_core.jaxtyping import jaxtyped
from ydt_core.nn.modules import ModuleBase, ModuleConfigBase

from .kernels.triton._pool import PoolKeys


@dataclass(frozen=True)
class PooledSequenceData:
    """Block sequence metadata and its source-token geometry.

    ``sequence_data`` counts compressed blocks, not source tokens.
    ``position_indices`` stores the first source token's model position for
    external RoPE. ``source_block_starts`` and inclusive ``source_block_ends``
    address packed source rows for causality, independently of model positions.
    ``sample_ids`` refers to the original packed documents, including empty ones.
    """

    sequence_data: SequenceData
    position_indices: Int[Tensor, " c"] | Int[Tensor, "c 2"] | Int[Tensor, "c 3"]
    sample_ids: Int32[Tensor, " c"]
    source_block_starts: Int32[Tensor, " c"]
    source_block_ends: Int32[Tensor, " c"]


def pooled_sequence_data(data: SequenceData, ratio: int) -> SequenceData:
    """Derive compressed geometry independently on CPU and CUDA."""
    return SequenceData(
        lengths_cpu=data.lengths_cpu // ratio,
        offsets_cpu=torch.nn.functional.pad(
            (data.lengths_cpu // ratio).cumsum(0, dtype=torch.int32), (1, 0)
        ),
        lengths=data.lengths // ratio,
        offsets=torch.nn.functional.pad(
            (data.lengths // ratio).cumsum(0, dtype=torch.int32), (1, 0)
        ),
        max_length=data.max_length // ratio,
    )


@attrs.define(slots=False)
class TokenPoolerConfigBase(ModuleConfigBase["TokenPoolerBase"]):
    ratio: int


@attrs.define(slots=False)
class AvgPoolerConfig(TokenPoolerConfigBase):
    """GQSA pooling of already projected keys without normalization or RoPE."""

    type: ClassVar[str] = "avg_pool"

    def build_module(self) -> "AvgPooler":
        return AvgPooler(self)


class TokenPoolerBase(ModuleBase, abc.ABC):
    """Return pooled keys and their packed-sequence metadata."""

    @abc.abstractmethod
    def forward(
        self,
        hidden_states: Float[Tensor, "t d"],
        sequence_data: SequenceData,
        *,
        position_indices: Int[Tensor, " t"] | Int[Tensor, "t 2"] | Int[Tensor, "t 3"],
    ) -> tuple[Float[Tensor, "c d"], PooledSequenceData]: ...


class AvgPooler(TokenPoolerBase):
    """Average projected keys; no gate, positional bias or parameters."""

    def __init__(self, config: AvgPoolerConfig) -> None:
        super().__init__()
        self.config = config
        assert config.ratio > 0, "ratio must be positive"

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        hidden_states: Float[Tensor, "t d"],
        sequence_data: SequenceData,
        *,
        position_indices: Int[Tensor, " t"] | Int[Tensor, "t 2"] | Int[Tensor, "t 3"],
    ) -> tuple[Float[Tensor, "c d"], PooledSequenceData]:
        ratio = self.config.ratio
        pooled_data = pooled_sequence_data(sequence_data, ratio)
        entry_ids = torch.arange(
            int(pooled_data.offsets_cpu[-1]),
            device=hidden_states.device,
            dtype=torch.int32,
        )
        sample_ids = (
            torch.bucketize(entry_ids, pooled_data.offsets, right=True, out_int32=True)
            - 1
        )
        block_ids = entry_ids - pooled_data.offsets[sample_ids]
        starts = sequence_data.offsets[sample_ids] + block_ids * ratio
        entries = cast(
            "Tensor",
            PoolKeys.apply(hidden_states, starts, ratio),  # type: ignore[no-untyped-call]
        )
        return entries, PooledSequenceData(
            sequence_data=pooled_data,
            position_indices=position_indices[starts],
            sample_ids=sample_ids,
            source_block_starts=starts,
            source_block_ends=starts + ratio - 1,
        )


class IdentityPooler(TokenPoolerBase):
    """Keep every token as a separate key."""

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        hidden_states: Float[Tensor, "t d"],
        sequence_data: SequenceData,
        *,
        position_indices: Int[Tensor, " t"] | Int[Tensor, "t 2"] | Int[Tensor, "t 3"],
    ) -> tuple[Float[Tensor, "t d"], PooledSequenceData]:
        rows = torch.arange(
            hidden_states.shape[0], device=hidden_states.device, dtype=torch.int32
        )
        sample_ids = (
            torch.bucketize(rows, sequence_data.offsets, right=True, out_int32=True) - 1
        )
        return hidden_states, PooledSequenceData(
            sequence_data=sequence_data,
            position_indices=position_indices,
            sample_ids=sample_ids,
            source_block_starts=rows,
            source_block_ends=rows,
        )
