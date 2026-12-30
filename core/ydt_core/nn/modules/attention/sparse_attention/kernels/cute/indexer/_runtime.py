# ruff: noqa: N803

from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
from threading import Lock
from typing import Any

import cutlass as cl
import cutlass.cute as cute
import torch
import triton as tr
import triton.language as tl
from torch import Tensor

from ._topk import SMEM_COLUMNS, RouteTopK
from .backends.sm90 import Score as HopperScore
from .backends.sm100 import Score as BlackwellScore

WORKSPACE_BYTES = 1024**3
WORKSPACE_BYTES_PER_SCORE = 4 + 8  # FP32 score and two int32 scratch entries
_CACHE_LIMIT = 128
_UINT16_COLUMNS = 1 << 16
_HOPPER_MAJOR = 9
_BLACKWELL_MAJOR = 10
_STATIC_STRIDE_HEADS = (1, 2)
_LINEAR_WIDTH_LIMIT = 32768
_cache: OrderedDict[tuple[object, ...], Any] = OrderedDict()
_lock = Lock()


@tr.jit(do_not_specialize=["B", "Q_OFFSET", "Q_LEN"])  # type: ignore[misc]
def _build_tile_map(
    CQ: tl.tensor,
    CK: tl.tensor,
    Prefix: tl.tensor,
    Map: tl.tensor,
    Lengths: tl.tensor,
    B: tl.tensor,
    BLOCK_Q: tl.constexpr,
    Q_OFFSET: tl.tensor,
    Q_LEN: tl.tensor,
    RATIO: tl.constexpr,
) -> None:
    local_tile = tl.program_id(0)
    total = tl.load(Prefix + B)
    lo = 0
    hi = B
    # A chunk can start inside a document tile. Find that tile in the shared prefix.
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if tl.load(CQ + mid + 1) <= Q_OFFSET:
            lo = mid + 1
        else:
            hi = mid
    first_doc = lo
    tile = (
        tl.load(Prefix + first_doc)
        + (Q_OFFSET - tl.load(CQ + first_doc)) // BLOCK_Q
        + local_tile
    )
    hi = B
    while lo < hi:
        mid = lo + (hi - lo) // 2
        end = tl.load(Prefix + mid + 1)
        if tile >= end:
            lo = mid + 1
        else:
            hi = mid
    active = tile < total
    doc = tl.minimum(lo, B - 1)
    doc_start = tl.load(CQ + doc)
    tile_start = doc_start + (tile - tl.load(Prefix + doc)) * BLOCK_Q
    start = tl.maximum(tile_start - Q_OFFSET, 0)
    end = tl.minimum(tl.load(CQ + doc + 1) - Q_OFFSET, Q_LEN)
    end = tl.minimum(end, tile_start - Q_OFFSET + BLOCK_Q)
    active = active & (start < end)
    ks = tl.load(CK + doc)
    kl = tl.load(CK + doc + 1) - ks
    tl.store(Map + local_tile * 5, tl.where(active, start, -1))
    tl.store(Map + local_tile * 5 + 1, tl.where(active, end, 0))
    tl.store(Map + local_tile * 5 + 2, ks)
    tl.store(Map + local_tile * 5 + 3, kl)
    tl.store(Map + local_tile * 5 + 4, Q_OFFSET - doc_start + start)
    row = start + tl.arange(0, BLOCK_Q)
    valid = active & (row < end)
    tokens = Q_OFFSET - doc_start + row + 1
    count = tl.minimum(kl, tokens // RATIO)
    tl.store(Lengths + row, count, mask=valid)


def _score(
    q: Tensor,
    k: Tensor,
    mapping: Tensor,
    scores: Tensor,
    scale: float,
    prefix_stride: int,
    head_weights: Tensor | None = None,
    *,
    int64_index_cast: bool,
    paired: bool = False,
) -> None:
    if k.shape[0] == 0:
        return
    tensors = (q, k[:, None], mapping)
    # With many rows per thread, dynamic store offsets slow down small head counts.
    static_width = scores.shape[1] if q.shape[1] in _STATIC_STRIDE_HEADS else None
    key = (
        "score",
        q.device,
        tuple((tuple(t.shape[1:]), t.stride(), t.dtype) for t in tensors),
        static_width,
        head_weights.stride() if head_weights is not None else None,
        scale,
        prefix_stride,
        int64_index_cast,
        paired,
    )
    with _lock:
        if key not in _cache:
            args = [
                cute.runtime.make_fake_tensor(
                    cl.BFloat16
                    if t.dtype == torch.bfloat16
                    else cl.Float32
                    if t.dtype == torch.float32
                    else cl.Int32,
                    (cute.sym_int(), *t.shape[1:]),
                    t.stride(),
                    assumed_align=16,
                )
                for t in tensors
            ]
            args.append(
                cute.runtime.make_fake_compact_tensor(
                    cl.Float32,
                    (cute.sym_int(), static_width or cute.sym_int()),
                    stride_order=(1, 0),
                    assumed_align=scores.element_size(),
                )
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            weights = None
            if head_weights is not None:
                weights = cute.runtime.make_fake_tensor(
                    cl.BFloat16,
                    (cute.sym_int(), q.shape[1]),
                    head_weights.stride(),
                    assumed_align=head_weights.element_size(),
                )
            major, minor = torch.cuda.get_device_capability(q.device)
            geometry = (q.shape[1], q.shape[2], prefix_stride)
            scorer = (
                HopperScore(*geometry)
                if major == _HOPPER_MAJOR
                else BlackwellScore(*geometry, paired=paired)
            )
            _cache[key] = cute.compile(
                scorer,
                *args,
                weights,
                scale,
                int64_index_cast,
                stream,
                options=f"--enable-tvm-ffi --gpu-arch sm_{major}{minor}a",
            )
        _cache.move_to_end(key)
        compiled = _cache[key]
        if len(_cache) > _CACHE_LIMIT:
            _cache.popitem(last=False)
    compiled(*tensors, scores, head_weights)


def use_paired_score(q: Tensor, weights: Tensor | None, max_k: int, topk: int) -> bool:
    return (
        q.shape[1:] == (32, 128)
        and weights is not None
        and topk in (512, 2048)
        and SMEM_COLUMNS < max_k <= _UINT16_COLUMNS
        and torch.cuda.get_device_capability(q.device)[0] == _BLACKWELL_MAJOR
    )


def _topk(
    scores: Tensor, lengths: Tensor, heads: int, topk: int, *, score_scale: float = 1.0
) -> Any:
    # cuDNN specializes on shared-memory spill and the column index type.
    rows, width = scores.shape
    if width <= SMEM_COLUMNS:
        max_columns = SMEM_COLUMNS
    elif width <= _UINT16_COLUMNS:
        max_columns = _UINT16_COLUMNS
    else:
        max_columns = 2**31 - 1
    copy_bits = 256 if width % 8 == 0 and topk % 8 == 0 else 32
    # Account for the optional 1/sqrt(H) in the score scale when binning the head sum.
    coarse_scale = 128 / max(1.0, heads * score_scale)
    key = ("topk", scores.device, max_columns, copy_bits, coarse_scale, topk)
    with _lock:
        if key not in _cache:
            # cuDNN validates exact strides, including singleton dimensions.
            score_desc = scores.as_strided((rows, width), (width, 1))
            lengths_desc = lengths.as_strided((rows,), (1,))
            obj = RouteTopK(
                score_desc,
                lengths_desc,
                top_k=topk,
                next_n=1,
                return_val=False,
                tie_break=1,
            )
            if not obj.check_support():
                raise NotImplementedError("cuDNN top-k rejected the score geometry")
            obj.compile(
                coarse_scale=coarse_scale, max_columns=max_columns, copy_bits=copy_bits
            )
            _cache[key] = obj
        _cache.move_to_end(key)
        result = _cache[key]
        if len(_cache) > _CACHE_LIMIT:
            _cache.popitem(last=False)
        return result


def score_width(columns: int, heads: int) -> int:
    """Bucket static strides and align dynamic rows to a Blackwell key tile."""
    if heads in _STATIC_STRIDE_HEADS:
        if columns <= 512:  # noqa: PLR2004
            return 512
        if columns > _LINEAR_WIDTH_LIMIT:
            return 1 << (columns - 1).bit_length()
        return ((columns + 1023) // 1024) * 1024
    return ((columns + 127) // 128) * 128


@lru_cache(maxsize=64)
def _chunks(
    num_queries: int,
    max_k: int,
    budget: int,
    block_q: int,
    query_offset: int,
    ratio: int,
    heads: int,
    query_tile_size: int | None = None,
) -> tuple[tuple[int, int, int], ...]:
    if query_tile_size is not None and query_tile_size <= 0:
        raise ValueError("query_tile_size must be positive")

    def width(end: int) -> int:
        columns = min(max_k, (query_offset + end) // ratio)
        return score_width(max(1, columns), heads)

    # The GPU tile map supports partial tiles even when a full tile cannot fit.
    capacity = budget // WORKSPACE_BYTES_PER_SCORE
    max_rows = capacity // width(num_queries)
    if query_tile_size is not None:
        max_rows = min(max_rows, query_tile_size)
    while block_q > 1 and block_q > max_rows:
        block_q //= 2
    blocks = (num_queries + block_q - 1) // block_q

    def fit(begin: int) -> int:
        lo, hi = 0, blocks - begin
        if query_tile_size is not None:
            hi = min(hi, query_tile_size // block_q)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            end = min((begin + mid) * block_q, num_queries)
            if (end - begin * block_q) * width(end) <= capacity:
                lo = mid
            else:
                hi = mid - 1
        if lo == 0:
            raise RuntimeError("Indexer workspace cannot hold one query row")
        return lo

    result = []
    begin = 0
    while begin < blocks:
        tiles = fit(begin)
        start = begin * block_q
        end = min(start + tiles * block_q, num_queries)
        result.append((start, end - start, width(end)))
        begin += tiles
    return tuple(result)


def forward(
    q: Tensor,
    k: Tensor,
    cu_q: Tensor,
    cu_k: Tensor,
    max_k: int,
    query_offset: int,
    scale: float,
    head_weights: Tensor | None,
    ratio: int,
    topk: int,
    *,
    query_tile_size: int | None = None,
    workspace_bytes: int = WORKSPACE_BYTES,
) -> Tensor:
    paired = use_paired_score(q, head_weights, max_k, topk)
    block_q = 8 if paired else max(4, 128 // q.shape[1])
    batch = cu_q.numel() - 1
    counts = (cu_q.diff() - 1) // block_q + 1
    prefix = torch.cat((cu_q.new_zeros(1), counts.cumsum(0, dtype=torch.int32)))
    indices = torch.empty((q.shape[0], topk), device=q.device, dtype=torch.int32)
    chunks = _chunks(
        q.shape[0],
        max_k,
        workspace_bytes,
        block_q,
        query_offset,
        ratio,
        q.shape[1],
        query_tile_size,
    )
    _, scratch_rows, scratch_width = max(chunks, key=lambda item: item[1] * item[2])
    score_elements = scratch_rows * scratch_width
    score_buffer = torch.empty(score_elements, device=q.device, dtype=torch.float32)
    # The cached selector's descriptors describe its first call, not this chunk.
    scratch_bytes = score_elements * 8
    if score_elements * 4 + scratch_bytes > workspace_bytes:
        raise RuntimeError("cuDNN top-k workspace exceeds the memory budget")
    scratch = torch.empty(scratch_bytes, device=q.device, dtype=torch.uint8)
    weights = (
        head_weights.resolve_neg().contiguous() if head_weights is not None else None
    )
    # Divide by the default scale so the tiled and packed paths share an exact cache key.
    score_scale = abs(scale) / (q.shape[2] ** -0.5)
    for begin, rows, width in chunks:
        chunk = slice(begin, begin + rows)
        # The first document can start mid-tile, contributing up to one extra tile.
        bound = min(rows, (rows + (block_q - 1) * (batch + 1)) // block_q)
        chunk_offset = query_offset + begin
        mapping = torch.empty((bound, 5), device=q.device, dtype=torch.int32)
        lengths = torch.empty(rows, device=q.device, dtype=torch.int32)
        _build_tile_map[(bound,)](
            cu_q,
            cu_k,
            prefix,
            mapping,
            lengths,
            batch,
            block_q,
            chunk_offset,
            rows,
            ratio,
            num_warps=1,
        )
        scores = score_buffer[: rows * width].view(rows, width)
        _score(
            q[chunk],
            k,
            mapping,
            scores,
            scale,
            ratio,
            weights[chunk] if weights is not None else None,
            int64_index_cast=q.numel() > 2**31 or score_elements > 2**31,
            paired=paired,
        )
        selector = _topk(scores, lengths, q.shape[1], topk, score_scale=score_scale)
        selector.execute(scores, lengths, out_indices=indices[chunk], workspace=scratch)
    stream = torch.cuda.current_stream(q.device)
    for tensor in (q, k, cu_q, cu_k):
        tensor.record_stream(stream)
    if head_weights is not None:
        head_weights.record_stream(stream)
    return indices
