# flake8: noqa: F722
"""Tiled Lightning indexer scoring over packed sequences."""

import abc
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise

import torch
from beartype import beartype
from jaxtyping import Float, Float32, Int32
from torch import Tensor

from ydt_core.data.batch import SequenceData
from ydt_core.device import has_cuda_capability
from ydt_core.jaxtyping import jaxtyped

from .kernels.cute.indexer._runtime import score_width
from .kernels.cute.indexer.api import indexer_scores as cute_indexer_scores
from .kernels.triton.indexer.api import indexer_scores as triton_indexer_scores


@dataclass(frozen=True)
class IndexerKeyData:
    """Key rows and their document/causal geometry, independent of projection.

    Source positions are inclusive packed-token positions used for causality.
    Within each document, key j ends at token (j + 1) * prefix_stride - 1.
    """

    sequence_data: SequenceData
    sample_ids: Int32[Tensor, " c"]
    source_positions: Int32[Tensor, " c"]
    prefix_stride: int


class IndexerScorerImplBase(abc.ABC):
    @jaxtyped(typechecker=beartype)
    def score_tiles(
        self,
        q: Float[Tensor, "q h d"],
        k: Float[Tensor, "c d"],
        weights: Float[Tensor, "q h"] | None,
        *,
        head_scale: float,
        score: Float32[Tensor, " workspace"],
        lengths: Int32[Tensor, " q"],
        query_sample_ids: Int32[Tensor, " q"],
        query_sequence: SequenceData,
        key_data: IndexerKeyData,
        tile_size: int,
        int64_index_cast: bool,
        query_start: int = 0,
    ) -> Iterator[Float32[Tensor, "rows candidates"]]:
        """Yield document-local scores for consecutive query rows in packed order.

        Only columns within each row's candidate prefix are defined. The caller
        supplies a buffer large enough for the largest aligned tile.
        Clone a tile if its values must survive the next iteration.
        """
        offsets = query_sequence.offsets_cpu
        key_lengths = key_data.sequence_data.lengths_cpu
        for start in range(0, q.shape[0], tile_size):
            end = min(start + tile_size, q.shape[0])
            begin_row, end_row = query_start + start, query_start + end
            first = int(torch.searchsorted(offsets, begin_row, right=True)) - 1
            last = int(torch.searchsorted(offsets, end_row)) - 1
            width = min(
                int(key_lengths[last]),
                (end_row - int(offsets[last])) // key_data.prefix_stride,
            )
            if last > first:
                width = max(width, int(key_lengths[first:last].max()))
            width = score_width(width, q.shape[1])
            rows = slice(start, end)
            tile = score[: (end - start) * width].view(end - start, width)
            yield self(
                q[rows],
                k,
                None if weights is None else weights[rows],
                head_scale=head_scale,
                score=tile,
                lengths=lengths[rows],
                query_sample_ids=query_sample_ids[rows],
                query_sequence=query_sequence.slice(begin_row, end_row),
                key_data=key_data,
                first_document=first,
                first_document_offset=begin_row - int(offsets[first]),
                int64_index_cast=int64_index_cast,
            )

    @abc.abstractmethod
    @jaxtyped(typechecker=beartype)
    def __call__(
        self,
        q: Float[Tensor, "q h d"],
        k: Float[Tensor, "c d"],
        weights: Float[Tensor, "q h"] | None,
        *,
        head_scale: float,
        score: Float32[Tensor, "q candidates"],
        lengths: Int32[Tensor, " q"],
        query_sample_ids: Int32[Tensor, " q"],
        query_sequence: SequenceData,
        key_data: IndexerKeyData,
        first_document: int,
        first_document_offset: int,
        int64_index_cast: bool,
    ) -> Float32[Tensor, "q candidates"]:
        """Score a tile with rebased query metadata and the index of its first document."""
        ...


class TorchIndexerScorer(IndexerScorerImplBase):
    @jaxtyped(typechecker=beartype)
    def __call__(
        self,
        q: Float[Tensor, "q h d"],
        k: Float[Tensor, "c d"],
        weights: Float[Tensor, "q h"] | None,
        *,
        head_scale: float,
        score: Float32[Tensor, "q candidates"],
        lengths: Int32[Tensor, " q"],
        query_sample_ids: Int32[Tensor, " q"],
        query_sequence: SequenceData,
        key_data: IndexerKeyData,
        first_document: int,
        first_document_offset: int,
        int64_index_cast: bool,
    ) -> Float32[Tensor, "q candidates"]:
        offsets = query_sequence.offsets_cpu.tolist()
        key_offsets = key_data.sequence_data.offsets_cpu
        for doc, (begin, end) in enumerate(pairwise(offsets), start=first_document):
            key_start = int(key_offsets[doc])
            width = min(score.shape[1], int(key_offsets[doc + 1]) - key_start)
            if begin == end or not width:
                continue
            keys = slice(key_start, key_start + width)
            head_weights = 1 if weights is None else weights[begin:end, :, None].float()
            tile_scores = (
                (q[begin:end].float() @ k[keys].float().T).float().relu() * head_weights
            ).sum(dim=1) * head_scale
            score[begin:end, :width] = tile_scores
        return score


class TritonIndexerScorer(IndexerScorerImplBase):
    @jaxtyped(typechecker=beartype)
    def __call__(
        self,
        q: Float[Tensor, "q h d"],
        k: Float[Tensor, "c d"],
        weights: Float[Tensor, "q h"] | None,
        *,
        head_scale: float,
        score: Float32[Tensor, "q candidates"],
        lengths: Int32[Tensor, " q"],
        query_sample_ids: Int32[Tensor, " q"],
        query_sequence: SequenceData,
        key_data: IndexerKeyData,
        first_document: int,
        first_document_offset: int,
        int64_index_cast: bool,
    ) -> Float32[Tensor, "q candidates"]:
        assert has_cuda_capability(9, 0), (
            "Triton indexer requires Hopper or newer (SM90+)"
        )
        return triton_indexer_scores(
            q,
            k,
            weights,
            head_scale=head_scale,
            out=score,
            lengths=lengths,
            indices=None,
            query_sequence=query_sequence,
            key_sequence=key_data.sequence_data,
            first_document=first_document,
            query_sample_ids=query_sample_ids,
            first_document_offset=first_document_offset,
            prefix_stride=key_data.prefix_stride,
            int64_index_cast=int64_index_cast,
        )


class CuTeIndexerScorer(IndexerScorerImplBase):
    @jaxtyped(typechecker=beartype)
    def __call__(
        self,
        q: Float[Tensor, "q h d"],
        k: Float[Tensor, "c d"],
        weights: Float[Tensor, "q h"] | None,
        *,
        head_scale: float,
        score: Float32[Tensor, "q candidates"],
        lengths: Int32[Tensor, " q"],
        query_sample_ids: Int32[Tensor, " q"],
        query_sequence: SequenceData,
        key_data: IndexerKeyData,
        first_document: int,
        first_document_offset: int,
        int64_index_cast: bool,
    ) -> Float32[Tensor, "q candidates"]:
        assert has_cuda_capability(9, 0), (
            "CuTe indexer requires Hopper or newer (SM90+)"
        )
        return cute_indexer_scores(
            q,
            k,
            weights,
            head_scale=head_scale,
            out=score,
            query_sequence=query_sequence,
            key_sequence=key_data.sequence_data,
            first_document=first_document,
            query_sample_ids=query_sample_ids,
            first_document_offset=first_document_offset,
            prefix_stride=key_data.prefix_stride,
            int64_index_cast=int64_index_cast,
        )
