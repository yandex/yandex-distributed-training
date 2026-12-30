# mypy: ignore-errors
# ruff: noqa: N812
"""FP32 predictor gradients for the two- and four-stream TileLang readers."""

import tilelang
from tilelang import language as T

_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_VECTORIZE_256: True,
}


@tilelang.jit(pass_configs=_PASS_CONFIGS)
def collapse_coefficient_backward_cuda(streams, collapsed_grad, result):
    num_tokens = T.dynamic("num_tokens")
    num_streams = T.const("num_streams")
    hidden_size = T.const("hidden_size")
    vec = T.min(8, hidden_size // 32)
    padded_hidden_size = T.ceildiv(hidden_size, 32 * vec) * (32 * vec)
    streams: T.Tensor[(num_tokens, num_streams, hidden_size), T.bfloat16]
    collapsed_grad: T.Tensor[(num_tokens, hidden_size), T.bfloat16]
    result: T.Tensor[(num_tokens, num_streams), T.float32]

    with T.Kernel(num_tokens, threads=num_streams * 32) as token:
        product = T.alloc_fragment((num_streams, padded_hidden_size), T.float32)
        reduced = T.alloc_fragment((num_streams,), T.float32)
        T.annotate_layout(
            {
                product: T.Fragment(
                    (num_streams, padded_hidden_size),
                    lambda s, h: (
                        s * 32 + (h // vec) % 32,
                        (h // (32 * vec)) * vec + h % vec,
                    ),
                )
            }
        )
        for s, h in T.Parallel(num_streams, padded_hidden_size):
            if h < hidden_size:
                product[s, h] = T.cast(streams[token, s, h], T.float32) * T.cast(
                    collapsed_grad[token, h], T.float32
                )
            else:
                product[s, h] = 0.0
        T.reduce_sum(product, reduced, dim=1)
        T.copy(reduced, result[token, 0])


@tilelang.jit(pass_configs=_PASS_CONFIGS, compile_flags=["--fmad=false"])
def prepare_predictor_backward_cuda(
    grad_z,
    raw_projection,
    rstd,
    grad_projection,
    norm_factor,
    hidden_width: int,
    token_block_size: int = 32,
):
    num_tokens = T.dynamic("num_tokens")
    num_coeffs = T.const("num_coeffs")
    grad_z: T.Tensor[(num_tokens, num_coeffs), T.float32]
    raw_projection: T.Tensor[(num_tokens, num_coeffs), T.float32]
    rstd: T.Tensor[(num_tokens,), T.float32]

    grad_projection: T.Tensor[(num_tokens, num_coeffs), T.float32]
    norm_factor: T.Tensor[(num_tokens,), T.float32]

    with T.Kernel(T.ceildiv(num_tokens, token_block_size), threads=128) as pid:
        grad = T.alloc_fragment((token_block_size, num_coeffs), T.float32)
        raw = T.alloc_fragment((token_block_size, num_coeffs), T.float32)
        products = T.alloc_fragment((token_block_size, num_coeffs), T.float32)
        grad_rstd = T.alloc_fragment((token_block_size,), T.float32)
        inverse = T.alloc_fragment((token_block_size,), T.float32)
        factor = T.alloc_fragment((token_block_size,), T.float32)
        T.copy(grad_z[pid * token_block_size, 0], grad)
        T.copy(raw_projection[pid * token_block_size, 0], raw)
        T.copy(rstd[pid * token_block_size], inverse)
        for i, j in T.Parallel(token_block_size, num_coeffs):
            products[i, j] = grad[i, j] * raw[i, j]
            grad[i, j] *= inverse[i]
        T.reduce_sum(products, grad_rstd, dim=1)
        for i in T.Parallel(token_block_size):
            # The consumer applies (2 * X) * factor, preserving RMS backward order.
            factor[i] = (
                (grad_rstd[i] * -0.5) * ((inverse[i] * inverse[i]) * inverse[i])
            ) / hidden_width
        T.copy(grad, grad_projection[pid * token_block_size, 0])
        T.copy(factor, norm_factor[pid * token_block_size])


@tilelang.jit(pass_configs=_PASS_CONFIGS, compile_flags=["--fmad=false"])
def predictor_input_backward_cuda(
    streams,
    weights,
    grad_projection,
    norm_factor,
    pre,
    collapsed_grad,
    result,
    fuse_collapse: bool = False,
    token_block_size: int = 16,
    hidden_block_size: int = 256,
    num_threads: int = 128,
):
    num_tokens = T.dynamic("num_tokens")
    num_streams = T.const("num_streams")
    hidden_size = T.const("hidden_size")
    num_coeffs = T.const("num_coeffs")
    streams: T.Tensor[(num_tokens, num_streams, hidden_size), T.bfloat16]
    weights: T.Tensor[(num_coeffs, num_streams * hidden_size), T.bfloat16]
    grad_projection: T.Tensor[(num_tokens, num_coeffs), T.float32]
    norm_factor: T.Tensor[(num_tokens,), T.float32]
    pre: T.Tensor[
        (num_tokens if fuse_collapse else 1, num_streams if fuse_collapse else 1),
        T.float32,
    ]
    collapsed_grad: T.Tensor[
        (num_tokens if fuse_collapse else 1, hidden_size if fuse_collapse else 1),
        T.bfloat16,
    ]

    result: T.Tensor[(num_tokens, num_streams, hidden_size), T.bfloat16]

    with T.Kernel(
        T.ceildiv(hidden_size, hidden_block_size),
        num_streams,
        T.ceildiv(num_tokens, token_block_size),
        threads=num_threads,
    ) as (pid_h, pid_s, pid_t):
        weight_tile = T.alloc_shared((num_coeffs, hidden_block_size), T.bfloat16)
        grad_tile = T.alloc_shared((token_block_size, num_coeffs), T.float32)
        accumulator = T.alloc_fragment((token_block_size, hidden_block_size), T.float32)
        output = T.alloc_fragment((token_block_size, hidden_block_size), T.bfloat16)
        T.copy(
            weights[0, pid_s * hidden_size + pid_h * hidden_block_size],
            weight_tile,
        )
        T.copy(grad_projection[pid_t * token_block_size, 0], grad_tile)
        T.clear(accumulator)

        for j in T.unroll(num_coeffs):
            for i, h in T.Parallel(token_block_size, hidden_block_size):
                accumulator[i, h] += grad_tile[i, j] * T.cast(
                    weight_tile[j, h], T.float32
                )

        for i, h in T.Parallel(token_block_size, hidden_block_size):
            token = pid_t * token_block_size + i
            column = pid_h * hidden_block_size + h
            x = T.cast(streams[token, pid_s, column], T.float32)
            predictor_grad = T.cast(
                accumulator[i, h] + (2.0 * x) * norm_factor[token], T.bfloat16
            )
            if fuse_collapse:
                collapse_grad = T.cast(
                    pre[token, pid_s]
                    * T.cast(collapsed_grad[token, column], T.float32),
                    T.bfloat16,
                )
                output[i, h] = T.cast(
                    T.cast(predictor_grad, T.float32)
                    + T.cast(collapse_grad, T.float32),
                    T.bfloat16,
                )
            else:
                output[i, h] = predictor_grad
        for i, h in T.Parallel(token_block_size, hidden_block_size):
            result[
                pid_t * token_block_size + i, pid_s, pid_h * hidden_block_size + h
            ] = output[i, h]
