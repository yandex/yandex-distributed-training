# flake8: noqa: F722
"""Sparse block selection over packed source tokens."""

from dataclasses import dataclass

import torch
from beartype import beartype
from jaxtyping import Bool, Int, Int32
from torch import Tensor
from torch.export import register_dataclass

from ydt_core.data.batch import SequenceData
from ydt_core.jaxtyping import jaxtyped


@dataclass(frozen=True)
class SparseAttentionLayout:
    """Mask geometry independent of the projected key/value tensors."""

    indexed_sample_ids: Int32[Tensor, " c"]
    indexed_source_block_ends: Int32[Tensor, " c"]
    query_sample_ids: Int32[Tensor, " t"]


@dataclass(frozen=True, eq=False)
class SparseSelection:
    """Indexer slots and their causal source-token geometry, shared by all heads.

    ``indices`` addresses compressed keys for indexer supervision; ``block_starts``
    addresses the original KV tensor. Invalid starts are encoded as ``-ratio``.
    The unfinished source block is represented separately by its start and length.
    Under CP query rows are local, while all source addresses remain global.
    """

    indices: Int[Tensor, "t selected"]
    block_starts: Int32[Tensor, "t selected"]
    query_sample_ids: Int32[Tensor, " t"]
    sequence_data: SequenceData
    tail_starts: Int32[Tensor, " t"]
    tail_lengths: Int32[Tensor, " t"]
    selection_block_size: int
    query_start: int = 0

    @classmethod
    @jaxtyped(typechecker=beartype)
    def from_indices(
        cls,
        indices: Int[Tensor, "t selected"],
        valid: Bool[Tensor, "t selected"],
        layout: SparseAttentionLayout,
        *,
        sequence_data: SequenceData,
        selection_block_size: int,
        query_start: int = 0,
    ) -> "SparseSelection":
        n_indexed = layout.indexed_sample_ids.shape[0]
        in_range = (indices >= 0) & (indices < n_indexed)
        safe = indices.clamp(0, n_indexed)
        samples = torch.nn.functional.pad(layout.indexed_sample_ids, (0, 1), value=-1)[
            safe
        ]
        ends = torch.nn.functional.pad(
            layout.indexed_source_block_ends, (0, 1), value=-1
        )[safe]
        rows = torch.arange(
            query_start,
            query_start + indices.shape[0],
            device=indices.device,
            dtype=torch.int32,
        )
        valid = (
            valid
            & in_range
            & (samples == layout.query_sample_ids[:, None])
            & (ends <= rows[:, None])
        )
        starts = sequence_data.offsets[layout.query_sample_ids]
        tail_lengths = (rows - starts + 1) % selection_block_size
        return cls(
            indices=indices,
            block_starts=torch.where(
                valid, ends - selection_block_size + 1, -selection_block_size
            ),
            query_sample_ids=layout.query_sample_ids,
            sequence_data=sequence_data,
            tail_starts=rows + 1 - tail_lengths,
            tail_lengths=tail_lengths,
            selection_block_size=selection_block_size,
            query_start=query_start,
        )

    @property
    def valid(self) -> Bool[Tensor, "t selected"]:
        return self.block_starts >= 0

    @jaxtyped(typechecker=beartype)
    def token_indices(
        self,
    ) -> tuple[Int32[Tensor, "t tokens"], Bool[Tensor, "t tokens"]]:
        """Expand complete source blocks and append each query's unfinished tail."""
        ratio = self.selection_block_size
        offsets = torch.arange(ratio, device=self.indices.device, dtype=torch.int32)
        indices = torch.cat(
            (
                (self.block_starts.unsqueeze(-1) + offsets).flatten(1),
                self.tail_starts[:, None] + offsets[:-1],
            ),
            dim=1,
        )
        valid = torch.cat(
            (
                self.valid.unsqueeze(-1).expand(-1, -1, ratio).flatten(1),
                offsets[:-1] < self.tail_lengths[:, None],
            ),
            dim=1,
        )
        return indices, valid


register_dataclass(
    SparseSelection,
    serialized_type_name="ydt_core.nn.modules.attention.sparse_attention.selection.SparseSelection",
)
