"""Triton kernels for dense scoring, selected-score recompute and backward."""

from itertools import product

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["first_document", "first_document_offset"])  # type: ignore[misc]
def indexer_tile_map_kernel(  # type: ignore[no-untyped-def]
    query_offsets_ptr,
    key_offsets_ptr,
    query_sample_ids_ptr,
    tile_map_ptr,
    regular_tiles,
    first_document,
    first_document_offset,
    sample_stride,
    block_queries: tl.constexpr,
    query_offset_stride: tl.constexpr,
    key_offset_stride: tl.constexpr,
):
    tile = tl.program_id(0)
    if tile < regular_tiles:
        row = tile * block_queries
        doc = tl.load(query_sample_ids_ptr + row * sample_stride) - first_document
    else:
        doc = (tile - regular_tiles + 1).to(tl.int32)
    doc_start = tl.load(query_offsets_ptr + doc * query_offset_stride)
    doc_end = tl.load(query_offsets_ptr + (doc + 1) * query_offset_stride)
    # Grid rows identify consecutive document-local blocks. A final short block
    # may have no grid row, so each subsequent document gets one more slot.
    if tile < regular_tiles:
        block = (tile * block_queries - doc_start) // block_queries
    else:
        block = tl.cdiv(doc_end, block_queries) - tl.cdiv(doc_start, block_queries)
    begin = doc_start + block * block_queries
    end = tl.minimum(begin + block_queries, doc_end)
    active = begin < end
    key_start = tl.load(key_offsets_ptr + doc * key_offset_stride)
    key_count = tl.load(key_offsets_ptr + (doc + 1) * key_offset_stride) - key_start
    position = begin - doc_start + tl.where(doc == 0, first_document_offset, 0)
    mapping = tile_map_ptr + tile * 5
    tl.store(mapping, tl.where(active, begin, -1))
    tl.store(mapping + 1, tl.where(active, end, 0))
    tl.store(mapping + 2, key_start)
    tl.store(mapping + 3, key_count)
    tl.store(mapping + 4, position)


@triton.autotune(
    configs=[
        triton.Config(
            {"block_keys": block_keys}, num_warps=num_warps, num_stages=num_stages
        )
        for block_keys, num_warps, num_stages in product(
            (32, 64, 128), (4, 8), (1, 2, 3)
        )
        if block_keys == 64 or num_stages < 3  # noqa: PLR2004
    ],
    key=[
        "num_heads",
        "head_dim",
        "has_weights",
        "int64_index_cast",
    ],
)  # type: ignore[misc]
@triton.jit(
    do_not_specialize=["score_width"],
    do_not_specialize_on_alignment=[
        "weight_ptr",
        "output_ptr",
    ],
)  # type: ignore[misc]
def indexer_forward_kernel(  # type: ignore[no-untyped-def]
    query_ptr,
    key_ptr,
    weight_ptr,
    output_ptr,
    tile_map_ptr,
    query_token_stride,
    query_head_stride,
    query_dim_stride: tl.constexpr,
    key_token_stride,
    key_dim_stride: tl.constexpr,
    weight_token_stride,
    weight_head_stride,
    score_width,
    prefix_stride: tl.constexpr,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    has_weights: tl.constexpr,
    head_scale: tl.constexpr,
    int64_index_cast: tl.constexpr,
    block_queries: tl.constexpr,
    block_keys: tl.constexpr,
    block_dim: tl.constexpr,
):
    index_dtype: tl.constexpr = tl.int64 if int64_index_cast else tl.int32
    tile = tl.program_id(0)
    query_lanes = tl.arange(0, block_queries)
    score_columns = tl.program_id(1) * block_keys + tl.arange(0, block_keys)
    dims = tl.arange(0, block_dim)
    mapping = tile_map_ptr + tile * 5
    query_begin = tl.load(mapping)
    queries = query_begin + query_lanes
    keys = tl.load(mapping + 2) + score_columns
    query_valid = (query_begin >= 0) & (queries < tl.load(mapping + 1))
    key_valid = (score_columns < score_width) & (score_columns < tl.load(mapping + 3))
    visible = query_valid[:, None] & key_valid[None, :]
    lengths = (tl.load(mapping + 4) + tl.arange(0, block_queries) + 1) // prefix_stride
    visible &= score_columns[None, :] < lengths[:, None]
    if tl.sum(visible.to(tl.int32)) > 0:
        scores = tl.full((block_queries, block_keys), 0, tl.float32)
        for head in tl.static_range(num_heads):
            q = tl.load(
                query_ptr
                + queries[:, None] * query_token_stride
                + head * query_head_stride
                + dims[None, :] * query_dim_stride,
                query_valid[:, None] & (dims[None, :] < head_dim),
                0,
            )
            k = tl.load(
                key_ptr
                + keys[None, :] * key_token_stride
                + dims[:, None] * key_dim_stride,
                key_valid[None, :] & (dims[:, None] < head_dim),
                0,
            )
            # Preserve FP32 inputs; BF16/FP16 operands use native tensor cores.
            if query_ptr.dtype.element_ty != key_ptr.dtype.element_ty:
                q = q.to(tl.float32)
                k = k.to(tl.float32)
            dots = tl.maximum(tl.dot(q, k, input_precision="tf32x3"), 0)
            if has_weights:
                weights = tl.load(
                    weight_ptr
                    + queries * weight_token_stride
                    + head * weight_head_stride,
                    query_valid,
                    0,
                ).to(tl.float32)
                dots *= weights[:, None]
            scores += dots
        tl.store(
            output_ptr
            + queries[:, None].to(index_dtype) * score_width
            + score_columns[None, :],
            scores * head_scale,
            mask=visible,
        )


@triton.autotune(
    configs=[
        triton.Config(
            {"block_keys": block_keys}, num_warps=num_warps, num_stages=num_stages
        )
        for block_keys, num_warps, num_stages in product(
            (32, 64, 128), (4, 8), (1, 2, 3)
        )
        if block_keys == 64 or num_stages < 3 or (block_keys == 32 and num_warps == 4)  # noqa: PLR2004
    ],
    key=[
        "num_heads",
        "head_dim",
        "has_weights",
    ],
)  # type: ignore[misc]
@triton.jit(
    do_not_specialize=[
        "query_token_stride",
        "query_head_stride",
        "key_token_stride",
        "weight_token_stride",
        "weight_head_stride",
        "index_row_stride",
        "index_col_stride",
        "num_keys",
        "num_candidates",
    ],
    do_not_specialize_on_alignment=["weight_ptr", "indices_ptr", "output_ptr"],
)  # type: ignore[misc]
def indexer_score_recompute_kernel(  # type: ignore[no-untyped-def]
    query_ptr,
    key_ptr,
    weight_ptr,
    indices_ptr,
    output_ptr,
    query_token_stride,
    query_head_stride,
    query_dim_stride: tl.constexpr,
    key_token_stride,
    key_dim_stride: tl.constexpr,
    weight_token_stride,
    weight_head_stride,
    index_row_stride,
    index_col_stride,
    num_keys,
    num_candidates,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    has_weights: tl.constexpr,
    head_scale: tl.constexpr,
    block_heads: tl.constexpr,
    block_keys: tl.constexpr,
    block_dim: tl.constexpr,
):
    query = tl.program_id(0)
    slots = tl.program_id(1) * block_keys + tl.arange(0, block_keys)
    heads = tl.arange(0, block_heads)
    dims = tl.arange(0, block_dim)
    indices = tl.load(
        indices_ptr + query * index_row_stride + slots * index_col_stride,
        slots < num_candidates,
        -1,
    )
    valid = (slots < num_candidates) & (indices >= 0) & (indices < num_keys)
    scores = tl.full((block_keys,), 0, tl.float32)
    if tl.sum(valid.to(tl.int32), axis=0) > 0:
        q = tl.load(
            query_ptr
            + query * query_token_stride
            + heads[:, None] * query_head_stride
            + dims[None, :] * query_dim_stride,
            (heads[:, None] < num_heads) & (dims[None, :] < head_dim),
            0,
        )
        k = tl.load(
            key_ptr
            + indices[None, :] * key_token_stride
            + dims[:, None] * key_dim_stride,
            valid[None, :] & (dims[:, None] < head_dim),
            0,
        )
        if q.dtype != k.dtype:
            q, k = q.to(tl.float32), k.to(tl.float32)
        head_scores = tl.maximum(tl.dot(q, k, input_precision="tf32x3"), 0)
        if has_weights:
            weights = tl.load(
                weight_ptr + query * weight_token_stride + heads * weight_head_stride,
                heads < num_heads,
                0,
            ).to(tl.float32)
            head_scores *= weights[:, None]
        scores = tl.sum(head_scores, axis=0) * head_scale
    tl.store(
        output_ptr + query * num_candidates + slots,
        tl.where(valid, scores, 0),
        slots < num_candidates,
    )


@triton.jit(
    do_not_specialize=[
        "index_row_stride",
        "index_col_stride",
        "grad_row_stride",
        "grad_col_stride",
        "num_keys",
        "num_candidates",
    ],
    do_not_specialize_on_alignment=["indices_ptr", "grad_scores_ptr", "bounds_ptr"],
)  # type: ignore[misc]
def indexer_candidate_bounds_kernel(  # type: ignore[no-untyped-def]
    indices_ptr,
    grad_scores_ptr,
    bounds_ptr,
    index_row_stride,
    index_col_stride,
    grad_row_stride,
    grad_col_stride,
    num_keys,
    num_candidates,
    selected: tl.constexpr,
    block_slots: tl.constexpr,
    int64_index_cast: tl.constexpr,
):
    index_dtype: tl.constexpr = tl.int64 if int64_index_cast else tl.int32
    query = tl.program_id(0).to(index_dtype)
    first = tl.full((), num_candidates, tl.int32)
    last = tl.full((), -1, tl.int32)
    for begin in range(tl.cdiv(num_candidates, block_slots)):
        slots = begin * block_slots + tl.arange(0, block_slots)
        columns = slots.to(index_dtype)
        if selected:
            indices = tl.load(
                indices_ptr + query * index_row_stride + columns * index_col_stride,
                slots < num_candidates,
                -1,
            )
        else:
            indices = slots
        valid = (slots < num_candidates) & (indices >= 0) & (indices < num_keys)
        grad = tl.load(
            grad_scores_ptr + query * grad_row_stride + columns * grad_col_stride,
            valid,
            0,
        )
        active = valid & (grad != 0)
        first = tl.minimum(
            first, tl.min(tl.where(active, slots, num_candidates), axis=0)
        )
        last = tl.maximum(last, tl.max(tl.where(active, slots, -1), axis=0))
    # Bounds, not a population count: holes and unsorted selections are legal.
    tl.store(bounds_ptr + query * 2, first)
    tl.store(bounds_ptr + query * 2 + 1, last + 1)


@triton.autotune(
    configs=[
        triton.Config(
            {"block_keys": block_keys}, num_warps=num_warps, num_stages=num_stages
        )
        for block_keys, num_warps, num_stages in product((32, 64), (4, 8), (1, 2, 3))
        if block_keys == 32 or num_stages < 3  # noqa: PLR2004
    ],
    key=[
        "num_heads",
        "head_dim",
        "selected",
        "has_weights",
        "int64_index_cast",
    ],
    reset_to_zero=["grad_key_ptr"],
)  # type: ignore[misc]
@triton.jit(
    do_not_specialize=[
        "query_token_stride",
        "query_head_stride",
        "key_token_stride",
        "weight_token_stride",
        "weight_head_stride",
        "index_row_stride",
        "index_col_stride",
        "grad_row_stride",
        "grad_col_stride",
        "num_keys",
        "num_candidates",
    ],
    do_not_specialize_on_alignment=[
        "weight_ptr",
        "indices_ptr",
        "grad_scores_ptr",
        "grad_query_ptr",
        "grad_key_ptr",
        "grad_weight_ptr",
        "bounds_ptr",
    ],
)  # type: ignore[misc]
def indexer_backward_kernel(  # type: ignore[no-untyped-def]
    query_ptr,
    key_ptr,
    weight_ptr,
    indices_ptr,
    grad_scores_ptr,
    grad_query_ptr,
    grad_key_ptr,
    grad_weight_ptr,
    bounds_ptr,
    query_token_stride,
    query_head_stride,
    query_dim_stride: tl.constexpr,
    key_token_stride,
    key_dim_stride: tl.constexpr,
    weight_token_stride,
    weight_head_stride,
    index_row_stride,
    index_col_stride,
    grad_row_stride,
    grad_col_stride,
    num_keys,
    num_candidates,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    selected: tl.constexpr,
    has_weights: tl.constexpr,
    scale: tl.constexpr,
    int64_index_cast: tl.constexpr,
    block_heads: tl.constexpr,
    block_keys: tl.constexpr,
    block_dim: tl.constexpr,
):
    index_dtype: tl.constexpr = tl.int64 if int64_index_cast else tl.int32
    query = tl.program_id(0).to(index_dtype)
    heads = tl.program_id(1) * block_heads + tl.arange(0, block_heads)
    dims = tl.arange(0, block_dim)
    q = tl.load(
        query_ptr
        + query * query_token_stride
        + heads[:, None] * query_head_stride
        + dims[None, :] * query_dim_stride,
        (heads[:, None] < num_heads) & (dims[None, :] < head_dim),
        0,
    )
    if has_weights:
        weights = tl.load(
            weight_ptr + query * weight_token_stride + heads * weight_head_stride,
            heads < num_heads,
            0,
        ).to(tl.float32)
    else:
        weights = tl.where(heads < num_heads, 1.0, 0.0)
    dq = tl.full((block_heads, block_dim), 0, tl.float32)
    dw = tl.full((block_heads,), 0, tl.float32)
    first = tl.load(bounds_ptr + query * 2)
    last = tl.load(bounds_ptr + query * 2 + 1)
    for begin in range(first // block_keys, tl.cdiv(last, block_keys)):
        slots = begin * block_keys + tl.arange(0, block_keys)
        columns = slots.to(index_dtype)
        if selected:
            indices = tl.load(
                indices_ptr + query * index_row_stride + columns * index_col_stride,
                slots < num_candidates,
                -1,
            )
        else:
            indices = slots
        valid = (slots < num_candidates) & (indices >= 0) & (indices < num_keys)
        grad = (
            tl.load(
                grad_scores_ptr + query * grad_row_stride + columns * grad_col_stride,
                valid,
                0,
            )
            * scale
        )
        valid = valid & (grad != 0)
        if tl.sum(valid.to(tl.int32), axis=0) > 0:
            k = tl.load(
                key_ptr
                + indices[None, :] * key_token_stride
                + dims[:, None] * key_dim_stride,
                valid[None, :] & (dims[:, None] < head_dim),
                0,
            )
            if q.dtype == k.dtype:
                dots = tl.dot(q, k, input_precision="tf32x3")
            else:
                dots = tl.dot(
                    q.to(tl.float32), k.to(tl.float32), input_precision="tf32x3"
                )
            ds = tl.where(dots > 0, weights[:, None] * grad[None, :], 0.0)
            dq += tl.dot(ds, tl.trans(k).to(tl.float32), input_precision="tf32x3")
            dk = tl.dot(tl.trans(ds), q.to(tl.float32), input_precision="tf32x3")
            # Invalid selection slots can alias key 0; zero atomics serialize there.
            tl.atomic_add(
                grad_key_ptr + indices[:, None] * head_dim + dims[None, :],
                dk,
                valid[:, None] & (dims[None, :] < head_dim) & (dk != 0),
                sem="relaxed",
            )
            if has_weights:
                dw += tl.sum(tl.maximum(dots, 0) * grad[None, :], axis=1)
    tl.store(
        grad_query_ptr
        + query * num_heads * head_dim
        + heads[:, None] * head_dim
        + dims[None, :],
        dq,
        (heads[:, None] < num_heads) & (dims[None, :] < head_dim),
    )
    if has_weights:
        tl.store(grad_weight_ptr + query * num_heads + heads, dw, heads < num_heads)
