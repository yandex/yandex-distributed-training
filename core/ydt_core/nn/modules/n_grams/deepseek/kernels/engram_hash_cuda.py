# Copyright (c) 2026 DeepSeek; see LICENSE.
# Adapted from TileKernels c1cf914a82e6901c679445f872051ce44ac2cc63.
# YDT: fuse history-window preparation and distribute hash heads across threads.
# ruff: noqa: N812
# mypy: ignore-errors

import tilelang
from tilelang import language as T


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def get_engram_hash_kernel_cuda(n_grams: int, heads: int, pad_id: int):
    num_inputs = T.dynamic("num_inputs")
    num_tokens = T.dynamic("num_tokens")
    threads = 128
    # Limit duplicated history loads while parallelizing the per-head remainders.
    lanes = min(heads, 4)

    @T.prim_func
    def kernel(
        combined: T.Tensor[(num_inputs,), T.int64],
        destinations: T.Tensor[(num_tokens,), T.int64],
        multipliers: T.Tensor[(n_grams,), T.int64],
        sizes: T.Tensor[(n_grams - 1, heads), T.int64],
        offsets: T.Tensor[(n_grams - 1, heads), T.int64],
        output: T.Tensor[(num_tokens, (n_grams - 1) * heads), T.int32],
    ):
        with T.Kernel(T.ceildiv(num_tokens * lanes, threads), threads=threads) as pid:
            tid = pid * threads + T.get_thread_binding()
            token_idx = tid // lanes
            lane = tid % lanes
            if token_idx >= num_tokens:
                T.thread_return()
            destination = destinations[token_idx]
            rolling = T.alloc_var(T.int64)
            blocked = T.alloc_var(T.bool)
            rolling = 0
            blocked = False
            for shift in T.unroll(n_grams):
                token = combined[destination - shift]
                blocked = blocked | (token == -1)
                value = T.if_then_else(blocked, T.cast(pad_id, T.int64), token)
                rolling = T.bitwise_xor(rolling, value * multipliers[shift])
                if shift > 0:
                    for group in T.unroll(T.ceildiv(heads, lanes)):
                        head_idx = group * lanes + lane
                        if head_idx < heads:
                            output[token_idx, (shift - 1) * heads + head_idx] = T.cast(
                                rolling % sizes[shift - 1, head_idx]
                                + offsets[shift - 1, head_idx],
                                T.int32,
                            )

    return kernel
