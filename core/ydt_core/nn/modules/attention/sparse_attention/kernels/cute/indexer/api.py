# flake8: noqa: F722
from typing import Any, Never, cast

import torch
from beartype import beartype
from jaxtyping import Float, Float32, Int32
from torch import Tensor

from ydt_core.data.batch import SequenceData
from ydt_core.jaxtyping import jaxtyped
from ydt_core.nn.modules.attention.sparse_attention.kernels.triton.indexer.api import (
    indexer_tile_map,
)

from ._runtime import WORKSPACE_BYTES, _score, _topk, forward
from .validation import validate


@jaxtyped(typechecker=beartype)
def indexer_topk(
    scores: Float32[Tensor, "q c"],
    topk: int,
    *,
    heads: int,
    lengths: Int32[Tensor, " q"],
) -> Int32[Tensor, "q {topk}"]:
    """Select document-local columns from a dense score tile on the current GPU."""
    rows, width = scores.shape
    if not scores.is_cuda or scores.device.index != torch.cuda.current_device():
        raise ValueError("CuTe top-k requires scores on the current CUDA device")
    scores = scores.contiguous()
    if scores.data_ptr() % 32:
        scores = scores.clone()
    lengths = lengths.contiguous()
    selector = _topk(scores, lengths, heads, topk)
    indices = scores.new_empty((rows, topk), dtype=torch.int32)
    workspace = scores.new_empty((rows * width * 8,), dtype=torch.uint8)
    selector.execute(scores, lengths, out_indices=indices, workspace=workspace)
    return indices


@torch.no_grad()
def sparse_indexer(
    q: Tensor,
    k: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    *,
    max_seqlen_q: int,
    max_seqlen_k: int,
    scale: float,
    head_weights: Tensor | None = None,
    compression_ratio: int,
    topk: int = 512,
    query_offset: int = 0,
    query_tile_size: int | None = None,
    workspace_bytes: int = WORKSPACE_BYTES,
) -> Tensor:
    """Select causal groups from normalized, RoPE-transformed packed Q/K.

    q/k are contiguous CUDA BF16 [total_q, H, D] and [total_k, D]. K is pooled
    per document and rotated at group-start positions. Supports H in
    {1, 2, 4, 8, 16, 32, 64} and D in {64, 128, 256}. topk must be in [1, 2048]
    and compression_ratio must be positive.
    Inputs must be on the current CUDA device.

    cu_seqlens_q and cu_seqlens_k are CUDA int32 [B+1] offsets starting at zero.
    Each nonempty document has floor(query_length / compression_ratio) keys.
    Q offsets describe the full batch; q holds its slice starting at query_offset.
    K offsets end at total_k. max_seqlen_q/k are per-document upper bounds.

    Each chunk fits both query_tile_size (if set) and the combined workspace_bytes
    budget for FP32 scores and top-k scratch.

    Returns int32 [total_q, topk] document-local pooled key indices, with -1
    for slots beyond the causal prefix. Optional BF16 head_weights
    [total_q, H] correspond to the local Q slice. Scores are
    scale * sum_heads(head_weights * relu(Q @ K.T)), with unit weights by default.
    Dot products and head reduction use FP32 on both SM90 and SM100.
    Different reduction orders can exchange nearly equal cutoff scores.
    Smaller local key indices win ties between bitwise-equal scores.
    Selected groups have no guaranteed order.
    """
    validate(q, k, head_weights)
    if q.shape[0] == 0:
        raise ValueError("Expected nonempty Q")
    if topk > 2048:  # noqa: PLR2004
        raise ValueError("CuTe top-k supports at most 2048 candidates")
    if query_offset + q.shape[0] >= 2**31 or k.shape[0] >= 2**31:
        raise ValueError("Token offsets must fit int32")
    return forward(
        q.contiguous(),
        k.contiguous(),
        cu_seqlens_q.contiguous(),
        cu_seqlens_k.contiguous(),
        max_seqlen_k,
        query_offset,
        scale,
        head_weights,
        compression_ratio,
        topk,
        query_tile_size=query_tile_size,
        workspace_bytes=workspace_bytes,
    )


class CuTeIndexerScore(torch.autograd.Function):
    # PyTorch's CopySlices expects the modified workspace view as the first input.
    @staticmethod
    def forward(
        ctx: Any,
        score: Float32[Tensor, "q s"],
        q: Float[Tensor, "q h d"],
        k: Float[Tensor, "c d"],
        weights: Float[Tensor, "q h"] | None,
        head_scale: float,
        mapping: Int32[Tensor, "tiles 5"],
        prefix_stride: int,
        int64_index_cast: bool,
    ) -> Float32[Tensor, "q s"]:
        if score.numel() and k.shape[0]:
            _score(
                q.contiguous(),
                k.contiguous(),
                mapping,
                score,
                head_scale,
                prefix_stride,
                weights.resolve_neg().contiguous() if weights is not None else None,
                int64_index_cast=int64_index_cast,
            )
        ctx.mark_dirty(score)
        return score

    @staticmethod
    def backward(ctx: Any, grad: Float32[Tensor, "q s"]) -> Never:
        raise NotImplementedError("CuTe indexer scoring does not support backward")


@jaxtyped(typechecker=beartype)
def indexer_scores(
    q: Float[Tensor, "q h d"],
    k: Float[Tensor, "c d"],
    weights: Float[Tensor, "q h"] | None,
    *,
    head_scale: float,
    out: Float32[Tensor, "q s"],
    query_sequence: SequenceData,
    key_sequence: SequenceData,
    first_document: int,
    first_document_offset: int,
    query_sample_ids: Int32[Tensor, " q"],
    prefix_stride: int,
    int64_index_cast: bool,
) -> Float32[Tensor, "q s"]:
    """Write visible document-local scores into the supplied contiguous FP32 tile.

    first_document_offset is the position of the first query within its document.
    This scorer supports forward only.
    """
    validate(q, k, weights)
    block_q = max(4, 128 // q.shape[1])
    mapping = indexer_tile_map(
        query_sequence,
        key_sequence,
        q.shape[0],
        first_document,
        first_document_offset,
        block_q,
        query_sample_ids,
    )
    return cast(
        "Tensor",
        CuTeIndexerScore.apply(  # type: ignore[no-untyped-call]
            out, q, k, weights, head_scale, mapping, prefix_stride, int64_index_cast
        ),
    )
