"""Direct compact-route attention; no global token expansion or score matrix."""

from itertools import product

import triton
import triton.language as tl

from ._routing_kernels import _route_metadata, _route_positions


@triton.jit
def _atomic_add_x4(pointer, value_0, value_1, value_2, value_3, mask):  # type: ignore[no-untyped-def]
    address = pointer.to(tl.uint64)
    tl.inline_asm_elementwise(
        asm="""
        {
            .reg .pred enabled;
            setp.ne.s32 enabled, $9, 0;
            @enabled atom.global.add.v4.f32
                {$0,$1,$2,$3}, [$4], {$5,$6,$7,$8};
        }
        """,
        constraints="=f,=f,=f,=f,l,f,f,f,f,r",
        args=[address, value_0, value_1, value_2, value_3, mask.to(tl.int32)],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
        is_pure=False,
        pack=1,
    )


@triton.autotune(  # type: ignore[misc]
    configs=[
        triton.Config(
            {"block_keys": block_keys}, num_warps=num_warps, num_stages=num_stages
        )
        for block_keys, num_warps, num_stages in product(
            (32, 64, 128), (4, 8), (1, 2, 3)
        )
        if block_keys == 64 or num_stages < 3  # noqa: PLR2004
    ],
    key=["num_heads", "num_kv_heads", "head_dim", "ratio", "int64_index_cast"],
)
@triton.jit  # type: ignore[misc]
def sparse_attention_forward_kernel(  # type: ignore[no-untyped-def]
    query_ptr,
    key_ptr,
    value_ptr,
    routes,
    output_ptr,
    lse_ptr,
    num_keys: tl.constexpr,
    route_width: tl.constexpr,
    query_token_stride: tl.constexpr,
    query_head_stride: tl.constexpr,
    query_dim_stride: tl.constexpr,
    key_token_stride: tl.constexpr,
    key_head_stride: tl.constexpr,
    key_dim_stride: tl.constexpr,
    value_token_stride: tl.constexpr,
    value_head_stride: tl.constexpr,
    value_dim_stride: tl.constexpr,
    num_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    ratio: tl.constexpr,
    softmax_scale: tl.constexpr,
    int64_index_cast: tl.constexpr,
    block_heads: tl.constexpr,
    block_keys: tl.constexpr,
):
    index_dtype: tl.constexpr = tl.int64 if int64_index_cast else tl.int32
    row = tl.program_id(0).to(index_dtype)
    kv_head = tl.program_id(1)
    group: tl.constexpr = num_heads // num_kv_heads
    group_heads = tl.program_id(2) * block_heads + tl.arange(0, block_heads)
    heads = kv_head * group + group_heads
    dims = tl.arange(0, head_dim)
    head_valid = group_heads < group
    q = tl.load(
        query_ptr
        + row * query_token_stride
        + heads[:, None] * query_head_stride
        + dims[None, :] * query_dim_stride,
        head_valid[:, None],
        0,
    )
    out_offsets = (row * num_heads + heads[:, None]) * head_dim + dims[None, :]
    acc = tl.full((block_heads, head_dim), 0, tl.float32)
    maximum = tl.full((block_heads,), -float("inf"), tl.float32)
    denominator = tl.full((block_heads,), 0, tl.float32)
    route = routes + row * (route_width + 3)
    selected_end, tail_start, route_end = _route_metadata(route, route_width, ratio)
    for begin in range(tl.cdiv(route_end, block_keys)):
        slots = begin * block_keys + tl.arange(0, block_keys)
        position, valid = _route_positions(
            route, slots, selected_end, tail_start, route_end, ratio, num_keys
        )
        position = position.to(index_dtype)
        k = tl.load(
            key_ptr
            + position[:, None] * key_token_stride
            + kv_head * key_head_stride
            + dims[None, :] * key_dim_stride,
            valid[:, None],
            0,
        )
        scores = tl.dot(q, tl.trans(k), input_precision="tf32x3") * softmax_scale
        scores = tl.where(valid[None, :], scores, -float("inf"))
        v = tl.load(
            value_ptr
            + position[:, None] * value_token_stride
            + kv_head * value_head_stride
            + dims[None, :] * value_dim_stride,
            valid[:, None],
            0,
        )
        new_max = tl.maximum(maximum, tl.max(scores, 1))
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        correction = tl.exp(maximum - safe_max)
        p = tl.exp(scores - safe_max[:, None])
        acc = tl.dot(
            p.to(v.dtype), v, acc * correction[:, None], input_precision="tf32x3"
        )
        denominator = denominator * correction + tl.sum(p, 1)
        maximum = new_max
    output = acc / tl.where(denominator > 0, denominator, 1.0)[:, None]
    lse = tl.where(denominator > 0, maximum + tl.log(denominator), -float("inf"))
    tl.store(output_ptr + out_offsets, output, head_valid[:, None])
    tl.store(lse_ptr + row * num_heads + heads, lse, head_valid)


@triton.autotune(  # type: ignore[misc]
    configs=[
        triton.Config(
            {"block_keys": block_keys}, num_warps=num_warps, num_stages=num_stages
        )
        for block_keys, num_warps, num_stages in product((32, 64), (4, 8), (1, 2, 3))
        if block_keys == 32 or num_stages < 3  # noqa: PLR2004
    ],
    key=["num_heads", "num_kv_heads", "head_dim", "ratio", "int64_index_cast"],
    reset_to_zero=["grad_key_ptr", "grad_value_ptr"],
)
@triton.jit  # type: ignore[misc]
def sparse_attention_backward_kernel(  # type: ignore[no-untyped-def]
    query_ptr,
    key_ptr,
    value_ptr,
    routes,
    output_ptr,
    lse_ptr,
    grad_output_ptr,
    grad_query_ptr,
    grad_key_ptr,
    grad_value_ptr,
    num_keys: tl.constexpr,
    route_width: tl.constexpr,
    query_token_stride: tl.constexpr,
    query_head_stride: tl.constexpr,
    query_dim_stride: tl.constexpr,
    key_token_stride: tl.constexpr,
    key_head_stride: tl.constexpr,
    key_dim_stride: tl.constexpr,
    value_token_stride: tl.constexpr,
    value_head_stride: tl.constexpr,
    value_dim_stride: tl.constexpr,
    num_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    ratio: tl.constexpr,
    softmax_scale: tl.constexpr,
    int64_index_cast: tl.constexpr,
    block_heads: tl.constexpr,
    block_keys: tl.constexpr,
):
    index_dtype: tl.constexpr = tl.int64 if int64_index_cast else tl.int32
    row = tl.program_id(0).to(index_dtype)
    kv_head = tl.program_id(1)
    group: tl.constexpr = num_heads // num_kv_heads
    group_heads = tl.program_id(2) * block_heads + tl.arange(0, block_heads)
    heads = kv_head * group + group_heads
    dims = tl.arange(0, head_dim)
    head_valid = group_heads < group
    q = tl.load(
        query_ptr
        + row * query_token_stride
        + heads[:, None] * query_head_stride
        + dims[None, :] * query_dim_stride,
        head_valid[:, None],
        0,
    )
    out_offsets = (row * num_heads + heads[:, None]) * head_dim + dims[None, :]
    grad_q = tl.full((block_heads, head_dim), 0, tl.float32)
    do = tl.load(grad_output_ptr + out_offsets, head_valid[:, None], 0)
    out = tl.load(output_ptr + out_offsets, head_valid[:, None], 0).to(tl.float32)
    delta = tl.sum(out * do.to(tl.float32), 1)
    lse = tl.load(lse_ptr + row * num_heads + heads, head_valid, 0)
    route = routes + row * (route_width + 3)
    selected_end, tail_start, route_end = _route_metadata(route, route_width, ratio)
    max_route_length: tl.constexpr = route_width * ratio + ratio - 1
    for begin in range(tl.cdiv(max_route_length, block_keys)):
        slots = begin * block_keys + tl.arange(0, block_keys)
        position, valid = _route_positions(
            route, slots, selected_end, tail_start, route_end, ratio, num_keys
        )
        position = position.to(index_dtype)
        k = tl.load(
            key_ptr
            + position[:, None] * key_token_stride
            + kv_head * key_head_stride
            + dims[None, :] * key_dim_stride,
            valid[:, None],
            0,
        )
        scores = tl.dot(q, tl.trans(k), input_precision="tf32x3") * softmax_scale
        scores = tl.where(valid[None, :], scores, -float("inf"))
        v = tl.load(
            value_ptr
            + position[:, None] * value_token_stride
            + kv_head * value_head_stride
            + dims[None, :] * value_dim_stride,
            valid[:, None],
            0,
        )
        p = tl.where(
            valid[None, :],
            tl.exp(scores - lse[:, None]),
            0.0,
        )
        dp = tl.dot(do, tl.trans(v), input_precision="tf32x3")
        ds = (p * (dp - delta[:, None]) * softmax_scale).to(k.dtype)
        grad_q = tl.dot(ds, k, grad_q, input_precision="tf32x3")
        dk = tl.dot(tl.trans(ds), q, input_precision="tf32x3")
        # Contiguous FP32 gradients and head_dim % 4 guarantee 16-byte alignment.
        dim_groups = tl.arange(0, head_dim // 4)
        safe_positions = tl.where(valid, position, 0)
        grad_offsets = (
            safe_positions[:, None] * num_kv_heads + kv_head
        ) * head_dim + dim_groups[None, :] * 4
        dk_even, dk_odd = tl.split(dk.reshape(block_keys, head_dim // 4, 2, 2))
        dk0, dk2 = tl.split(dk_even)
        dk1, dk3 = tl.split(dk_odd)
        _atomic_add_x4(grad_key_ptr + grad_offsets, dk0, dk1, dk2, dk3, valid[:, None])
        dv = tl.dot(tl.trans(p.to(do.dtype)), do, input_precision="tf32x3")
        dv_even, dv_odd = tl.split(dv.reshape(block_keys, head_dim // 4, 2, 2))
        dv0, dv2 = tl.split(dv_even)
        dv1, dv3 = tl.split(dv_odd)
        _atomic_add_x4(
            grad_value_ptr + grad_offsets, dv0, dv1, dv2, dv3, valid[:, None]
        )
    tl.store(grad_query_ptr + out_offsets, grad_q, head_valid[:, None])
