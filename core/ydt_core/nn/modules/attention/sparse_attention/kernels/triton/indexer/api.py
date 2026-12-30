# flake8: noqa: F722
"""Autograd interface for dense and selected Triton indexer scoring."""

import warnings
from typing import Any, cast

import torch
import triton
from beartype import beartype
from jaxtyping import Float, Float32, Int32
from torch import Tensor

from ydt_core.data.batch import SequenceData
from ydt_core.jaxtyping import jaxtyped

from ._kernels import (
    indexer_backward_kernel,
    indexer_candidate_bounds_kernel,
    indexer_forward_kernel,
    indexer_score_recompute_kernel,
    indexer_tile_map_kernel,
)

_QUERY_BLOCK_SIZE = 32


def indexer_tile_map(
    query_sequence: SequenceData,
    key_sequence: SequenceData,
    nq: int,
    first_document: int,
    first_document_offset: int,
    block_queries: int,
    query_sample_ids: Int32[Tensor, " q"],
) -> Int32[Tensor, "tiles 5"]:
    """Map each query span to its key range and its position within the document."""
    num_docs = query_sequence.lengths.numel()
    regular_tiles = triton.cdiv(nq, block_queries)
    num_tiles = regular_tiles + num_docs - 1 if nq else 0
    mapping = query_sequence.offsets.new_empty((num_tiles, 5))
    if num_tiles:
        indexer_tile_map_kernel[(num_tiles,)](
            query_sequence.offsets,
            key_sequence.offsets[first_document:],
            query_sample_ids,
            mapping,
            regular_tiles,
            first_document,
            first_document_offset,
            query_sample_ids.stride(0),
            block_queries,
            query_offset_stride=query_sequence.offsets.stride(0),
            key_offset_stride=key_sequence.offsets.stride(0),
            num_warps=1,
        )
    return mapping


@jaxtyped(typechecker=beartype)
def indexer_score_fwd(
    q: Float[Tensor, "q h d"],
    k: Float[Tensor, "c d"],
    weights: Float[Tensor, "q h"] | None,
    *,
    head_scale: float,
    out: Float32[Tensor, "q s"],
    indices: Int32[Tensor, "q s"] | None,
    query_sequence: SequenceData,
    key_sequence: SequenceData,
    first_document: int,
    first_document_offset: int,
    prefix_stride: int,
    query_sample_ids: Int32[Tensor, " q"],
    int64_index_cast: bool,
) -> Float32[Tensor, "q s"]:
    nq, heads, dim = q.shape
    width = out.shape[1]
    if not out.numel() or not k.shape[0]:
        return out if indices is None else out.zero_()
    wstrides = (0, 0) if weights is None else weights.stride()
    if indices is None:
        tile_map = indexer_tile_map(
            query_sequence,
            key_sequence,
            nq,
            first_document,
            first_document_offset,
            _QUERY_BLOCK_SIZE,
            query_sample_ids,
        )
        indexer_forward_kernel[
            lambda meta: (
                tile_map.shape[0],
                triton.cdiv(width, meta["block_keys"]),
            )
        ](
            q,
            k,
            weights,
            out,
            tile_map,
            *q.stride(),
            *k.stride(),
            *wstrides,
            width,
            prefix_stride,
            heads,
            dim,
            weights is not None,
            head_scale,
            int64_index_cast=int64_index_cast,
            block_queries=_QUERY_BLOCK_SIZE,
            block_dim=max(32, triton.next_power_of_2(dim)),
        )
    else:
        indexer_score_recompute_kernel[
            lambda meta: (nq, triton.cdiv(width, meta["block_keys"]))
        ](
            q,
            k,
            weights,
            indices,
            out,
            *q.stride(),
            *k.stride(),
            *wstrides,
            *indices.stride(),
            k.shape[0],
            width,
            heads,
            dim,
            weights is not None,
            head_scale,
            block_heads=max(16, triton.next_power_of_2(heads)),
            block_dim=max(16, triton.next_power_of_2(dim)),
            enable_fp_fusion=False,
        )
    return out


@jaxtyped(typechecker=beartype)
def indexer_score_bwd(
    q: Float[Tensor, "q h d"],
    k: Float[Tensor, "c d"],
    weights: Float[Tensor, "q h"] | None,
    *,
    head_scale: float,
    grad: Float32[Tensor, "q s"],
    indices: Int32[Tensor, "q s"] | None,
    int64_index_cast: bool,
    return_fp32: bool = False,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Accumulate once into FP32 dK; optionally defer rounding until loss scaling."""
    nq, heads, dim = q.shape
    dq = torch.empty(q.shape, device=q.device, dtype=torch.float32)
    dk = torch.zeros(k.shape, device=k.device, dtype=torch.float32)
    dw = (
        None
        if weights is None
        else torch.empty(weights.shape, device=q.device, dtype=torch.float32)
    )
    if nq == 0 or grad.shape[1] == 0:
        dq.zero_()
        if dw is not None:
            dw.zero_()
    else:
        grad = grad.contiguous()
        # Splitting wide head groups avoids oversized TF32x3 shared-memory tiles.
        block_heads = max(16, triton.next_power_of_2(heads))
        if dim > 128 and heads > 32:  # noqa: PLR2004
            block_heads = 16
        bounds = torch.empty((nq, 2), device=q.device, dtype=torch.int32)
        indexer_candidate_bounds_kernel[(nq,)](
            indices,
            grad,
            bounds,
            *((0, 0) if indices is None else indices.stride()),
            *grad.stride(),
            k.shape[0],
            grad.shape[1],
            indices is not None,
            1024,
            int64_index_cast=int64_index_cast,
        )
        indexer_backward_kernel[(nq, triton.cdiv(heads, block_heads))](
            q,
            k,
            weights,
            indices,
            grad,
            dq,
            dk,
            dw,
            bounds,
            *q.stride(),
            *k.stride(),
            *((0, 0) if weights is None else weights.stride()),
            *((0, 0) if indices is None else indices.stride()),
            *grad.stride(),
            k.shape[0],
            grad.shape[1],
            heads,
            dim,
            indices is not None,
            weights is not None,
            head_scale,
            int64_index_cast=int64_index_cast,
            block_heads=block_heads,
            block_dim=max(16, triton.next_power_of_2(dim)),
            enable_fp_fusion=False,
        )
    if return_fp32:
        return dq, dk, dw
    return (
        dq.to(q.dtype),
        dk.to(k.dtype),
        None if dw is None or weights is None else dw.to(weights.dtype),
    )


class TritonIndexerScore(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: Float[Tensor, "q h d"],
        k: Float[Tensor, "c d"],
        weights: Float[Tensor, "q h"] | None,
        head_scale: float,
        out: Float32[Tensor, "q s"],
        indices: Int32[Tensor, "q s"] | None,
        query_sequence: SequenceData,
        key_sequence: SequenceData,
        lengths: Int32[Tensor, " q"],
        first_document: int,
        first_document_offset: int,
        prefix_stride: int,
        query_sample_ids: Int32[Tensor, " q"],
        int64_index_cast: bool,
    ) -> Tensor:
        assert q.is_cuda, "Triton indexer scoring requires CUDA"
        key_starts = None
        if indices is not None or any(ctx.needs_input_grad):
            key_starts = key_sequence.offsets[query_sample_ids]
            if indices is not None:
                visible = (indices >= key_starts[:, None]) & (
                    indices < (key_starts + lengths)[:, None]
                )
                indices = indices.masked_fill(~visible, -1)
        indexer_score_fwd(
            q,
            k,
            weights,
            head_scale=head_scale,
            out=out,
            indices=indices,
            query_sequence=query_sequence,
            key_sequence=key_sequence,
            first_document=first_document,
            first_document_offset=first_document_offset,
            prefix_stride=prefix_stride,
            query_sample_ids=query_sample_ids,
            int64_index_cast=int64_index_cast,
        )
        ctx.mark_dirty(out)
        ctx.save_for_backward(q, k, weights, indices, key_starts, lengths)
        ctx.head_scale = head_scale
        ctx.int64_index_cast = int64_index_cast
        return out

    @staticmethod
    def backward(
        ctx: Any,
        grad: Float32[Tensor, "q s"],
    ) -> tuple[Tensor | None, ...]:
        q, k, weights, indices, key_starts, lengths = ctx.saved_tensors
        if indices is None:
            columns = torch.arange(grad.shape[1], device=q.device, dtype=torch.int32)
            indices = (key_starts[:, None] + columns).masked_fill(
                columns >= lengths[:, None], -1
            )
        dq, dk, dw = indexer_score_bwd(
            q,
            k,
            weights,
            head_scale=ctx.head_scale,
            grad=grad,
            indices=indices,
            int64_index_cast=ctx.int64_index_cast,
        )
        return (
            dq,
            dk,
            dw,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


@jaxtyped(typechecker=beartype)
def indexer_scores(
    q: Float[Tensor, "q h d"],
    k: Float[Tensor, "c d"],
    weights: Float[Tensor, "q h"] | None,
    *,
    head_scale: float,
    out: Float32[Tensor, "q s"],
    indices: Int32[Tensor, "q s"] | None,
    query_sequence: SequenceData,
    key_sequence: SequenceData,
    lengths: Int32[Tensor, " q"],
    first_document: int = 0,
    first_document_offset: int = 0,
    prefix_stride: int,
    query_sample_ids: Int32[Tensor, " q"],
    int64_index_cast: bool,
) -> Float32[Tensor, "q s"]:
    """Score document-local columns or recompute the supplied packed key indices.

    lengths supplies the same causal bounds for selected indices and backward.
    The caller supplies a contiguous FP32 output tile.
    Dense forward writes only the visible prefix derived from the document
    position and prefix_stride. Scores outside that prefix are undefined.
    """
    needs_backward = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (q, k, weights)
    )
    if needs_backward and torch.are_deterministic_algorithms_enabled():
        message = (
            "Triton indexer backward uses nondeterministic FP32 atomic dK accumulation"
        )
        if not torch.is_deterministic_algorithms_warn_only_enabled():
            raise RuntimeError(message)
        warnings.warn(message, stacklevel=2)
    return cast(
        "Tensor",
        TritonIndexerScore.apply(
            q.contiguous(),
            k.contiguous(),
            weights.contiguous() if weights is not None else None,
            head_scale,
            out,
            indices.contiguous() if indices is not None else None,
            query_sequence,
            key_sequence,
            lengths,
            first_document,
            first_document_offset,
            prefix_stride,
            query_sample_ids,
            int64_index_cast,
        ),  # type: ignore[no-untyped-call]
    )
