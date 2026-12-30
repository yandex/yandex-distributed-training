# flake8: noqa: F722
import abc
from typing import cast

import flashinfer
import torch
from beartype import beartype
from cudnn import DSA  # type: ignore[import-untyped]
from jaxtyping import Float32, Int, Int32
from torch import Tensor

from ydt_core.device import has_cuda_capability
from ydt_core.jaxtyping import jaxtyped

from .kernels.cute.indexer.api import indexer_topk


class IndexerTopKImplBase(abc.ABC):
    @abc.abstractmethod
    def __call__(
        self,
        scores: Float32[Tensor, "q c"],
        topk: int,
        *,
        lengths: Int32[Tensor, " q"],
    ) -> Int[Tensor, "q {topk}"]:
        """Select document-local columns within the first lengths[row] scores per row."""
        ...


class FlashInferIndexerTopKImpl(IndexerTopKImplBase):
    @jaxtyped(typechecker=beartype)
    def __call__(
        self,
        scores: Float32[Tensor, "q c"],
        topk: int,
        *,
        lengths: Int32[Tensor, " q"],
    ) -> Int[Tensor, "q {topk}"]:
        assert topk <= scores.shape[1]
        indices = flashinfer.top_k_ragged_transform(
            scores,
            torch.zeros_like(lengths),
            lengths,
            topk,
            deterministic=True,
            tie_break=flashinfer.TopKTieBreak.SMALL,
        )
        return cast("Tensor", indices)


class CuTeIndexerTopKImpl(IndexerTopKImplBase):
    def __init__(self, heads: int) -> None:
        self.heads = heads

    @jaxtyped(typechecker=beartype)
    def __call__(
        self,
        scores: Float32[Tensor, "q c"],
        topk: int,
        *,
        lengths: Int32[Tensor, " q"],
    ) -> Int[Tensor, "q {topk}"]:
        assert has_cuda_capability(9, 0), "CuTe top-k requires Hopper or newer (SM90+)"
        assert topk <= 2048, "CuTe top-k supports at most 2048 candidates"  # noqa: PLR2004
        assert topk <= scores.shape[1]
        return indexer_topk(scores, topk, heads=self.heads, lengths=lengths)


class CuDNNIndexerTopKImpl(IndexerTopKImplBase):
    @jaxtyped(typechecker=beartype)
    def __call__(
        self,
        scores: Float32[Tensor, "q c"],
        topk: int,
        *,
        lengths: Int32[Tensor, " q"],
    ) -> Int[Tensor, "q {topk}"]:
        assert has_cuda_capability(9, 0), "cuDNN top-k requires Hopper or newer (SM90+)"
        assert topk <= 2048, "cuDNN top-k supports at most 2048 candidates"  # noqa: PLR2004
        assert topk <= scores.shape[1]
        columns = max(32, scores.shape[1])
        if columns != scores.shape[1]:
            scores = torch.nn.functional.pad(scores, (0, columns - scores.shape[1]))
        result = DSA.indexer_top_k_wrapper(
            scores,
            lengths,
            top_k=topk,
            next_n=1,
            return_val=False,
            num_copy_bits=256 if topk % 8 == 0 else 32,
            tie_break=1,
        )
        return cast("Tensor", result["indices"])


class TorchIndexerTopKImpl(IndexerTopKImplBase):
    @jaxtyped(typechecker=beartype)
    def __call__(
        self,
        scores: Float32[Tensor, "q c"],
        topk: int,
        *,
        lengths: Int32[Tensor, " q"],
    ) -> Int[Tensor, "q {topk}"]:
        assert topk <= scores.shape[1]
        columns = torch.arange(scores.shape[1], device=scores.device, dtype=torch.int32)
        masked_scores = scores.masked_fill(columns >= lengths[:, None], -torch.inf)
        indices = torch.topk(masked_scores, topk, dim=-1, sorted=False).indices
        return indices.masked_fill_(indices >= lengths[:, None], -1)
