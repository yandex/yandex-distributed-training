"""BF16 tensor-core coefficient projection with FP32 RMS statistics."""
# ruff: noqa
# mypy: ignore-errors

import tilelang
from tilelang import language as T


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def mhc_predictor_fwd_cuda(
    streams,
    weight,
    projection,
    inverse_rms,
    eps: float,
    token_block: int = 64,
    coefficient_block: int = 32,
    hidden_block: int = 128,
    num_threads: int = 128,
):
    tokens = T.dynamic("tokens")
    hidden = T.const("hidden")
    coefficients = T.const("coefficients")
    streams: T.Tensor[(tokens, hidden), T.bfloat16]
    weight: T.Tensor[(coefficients, hidden), T.bfloat16]

    projection: T.Tensor[(tokens, coefficients), T.float32]
    inverse_rms: T.Tensor[(tokens, 1), T.float32]

    with T.Kernel(T.ceildiv(tokens, token_block), threads=num_threads) as block:
        x_shared = T.alloc_shared((token_block, hidden_block), T.bfloat16)
        weight_shared = T.alloc_shared((coefficient_block, hidden_block), T.bfloat16)
        product = T.alloc_fragment((token_block, coefficient_block), T.float32)
        product_partial = T.alloc_fragment((token_block, coefficient_block), T.float32)
        squares = T.alloc_fragment((token_block, hidden_block), T.float32)
        partial = T.alloc_fragment(token_block, T.float32)
        sum_squares = T.alloc_fragment(token_block, T.float32)
        rstd = T.alloc_fragment((token_block, 1), T.float32)
        T.clear(product)
        T.clear(sum_squares)

        for chunk in T.Pipelined(T.ceildiv(hidden, hidden_block), num_stages=2):
            T.copy(streams[block * token_block, chunk * hidden_block], x_shared)
            T.copy(weight[0, chunk * hidden_block], weight_shared)
            # Bound tensor-core accumulation length before summing partials in FP32.
            T.gemm(
                x_shared,
                weight_shared,
                product_partial,
                transpose_B=True,
                clear_accum=True,
            )
            for row, column in T.Parallel(token_block, coefficient_block):
                product[row, column] += product_partial[row, column]
            T.copy(x_shared, squares)
            for row, column in T.Parallel(token_block, hidden_block):
                squares[row, column] *= squares[row, column]
            T.reduce_sum(squares, partial, dim=1)
            for row in T.Parallel(token_block):
                sum_squares[row] += partial[row]

        for row in T.Parallel(token_block):
            rstd[row, 0] = T.rsqrt(sum_squares[row] / hidden + eps)
        T.copy(product, projection[block * token_block, 0])
        T.copy(rstd, inverse_rms[block * token_block, 0])
