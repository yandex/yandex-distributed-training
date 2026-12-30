# Copyright (c) 2026 DeepSeek; see LICENSE.
# TileKernels c1cf914a82e6901c679445f872051ce44ac2cc63.
# ruff: noqa
# mypy: ignore-errors
# fmt: off

import tilelang
from tilelang import language as T

_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL: 10,
    tilelang.PassConfigKey.TL_DISABLE_VECTORIZE_256: True,
}


@tilelang.jit(pass_configs=_PASS_CONFIGS)
def mhc_pre_apply_mix_fwd_cuda(
    x,
    mix,
    o,
    n_thr: int = 128,
    h_blk: int = 1024,
    use_pdl: bool = False,
):
    n = T.dynamic('n')
    mhc = T.const('mhc')
    h = T.const('h')

    x: T.Tensor[(n, mhc, h), T.bfloat16]
    mix: T.Tensor[(n, mhc), T.float32]
    o: T.Tensor[(n, h), T.bfloat16]

    h_ctas = h // h_blk
    with T.Kernel(n * h_ctas, threads=n_thr) as pid:
        pid_n = pid // h_ctas
        pid_h = pid % h_ctas
        if use_pdl:
            T.pdl_sync()
        mixl = T.alloc_fragment(mhc, T.float32)
        T.copy(mix[pid_n, 0], mixl)

        xs = T.alloc_shared((mhc, h_blk), T.bfloat16)
        xl = T.alloc_fragment((mhc, h_blk), T.float32)
        T.copy(x[pid_n, 0, pid_h * h_blk], xs, disable_tma=True)
        T.copy(xs, xl, disable_tma=True)

        os = T.alloc_shared(h_blk, T.bfloat16)
        ol = T.alloc_fragment(h_blk, T.float32)
        T.clear(ol)

        for i_mhc in T.serial(mhc):
            for i1_h in T.Parallel(h_blk):
                ol[i1_h] += mixl[i_mhc] * xl[i_mhc, i1_h]

        T.copy(ol, os, disable_tma=True)
        T.copy(os, o[pid_n, pid_h * h_blk], disable_tma=True)
        if use_pdl:
            T.pdl_trigger()


@tilelang.jit(pass_configs=_PASS_CONFIGS)
def _mhc_pre_apply_mix_bwd_partial_cuda(
    o_grad,
    x,
    mix,
    x_grad,
    n_thr: int = 128,
    h_blk: int = 1024,
    use_pdl: bool = False,
    accumulate: bool = True,
):
    vec = min(8, h_blk // 32)
    n = T.dynamic('n')
    mhc = T.const('mhc')
    h = T.const('h')

    o_grad: T.Tensor[(n, h), T.bfloat16]
    x: T.Tensor[(n, mhc, h), T.bfloat16]
    mix: T.Tensor[(n, mhc), T.float32]
    x_grad: T.Tensor[(n, mhc, h), T.bfloat16]

    h_ctas = h // h_blk
    partial = T.empty((n, h_ctas, mhc), T.float32)
    # Independent hidden chunks expose more parallelism than one CTA per token.
    with T.Kernel(n * h_ctas, threads=n_thr) as pid:
        pid_n = pid // h_ctas
        pid_h = pid % h_ctas
        if use_pdl:
            T.pdl_sync()
        product = T.alloc_fragment((mhc, h_blk), T.float32)
        xgl = T.alloc_fragment((mhc, h_blk), T.float32)
        reduced = T.alloc_fragment(mhc, T.float32)
        # A warp reduces each stream independently, avoiding CTA-wide barriers.
        layout = T.Fragment(
            (mhc, h_blk),
            lambda s, i: (
                (s % (n_thr // 32)) * 32 + (i // vec) % 32,
                (s // (n_thr // 32)) * (h_blk // 32)
                + (i // (32 * vec)) * vec
                + i % vec,
            ),
        )
        T.annotate_layout({product: layout, xgl: layout})
        for i_mhc, i_h in T.Parallel(mhc, h_blk):
            grad = T.cast(o_grad[pid_n, pid_h * h_blk + i_h], T.float32)
            product[i_mhc, i_h] = grad * T.cast(x[pid_n, i_mhc, pid_h * h_blk + i_h], T.float32)
            if accumulate:
                xgl[i_mhc, i_h] = T.cast(x_grad[pid_n, i_mhc, pid_h * h_blk + i_h], T.float32) + mix[pid_n, i_mhc] * grad
            else:
                xgl[i_mhc, i_h] = mix[pid_n, i_mhc] * grad
        T.reduce_sum(product, reduced, dim=1)
        T.copy(reduced, partial[pid_n, pid_h, 0])
        T.copy(xgl, x_grad[pid_n, 0, pid_h * h_blk])
        if use_pdl:
            T.pdl_trigger()
    return partial


@tilelang.jit(pass_configs=_PASS_CONFIGS)
def _mhc_pre_apply_mix_bwd_reduce_cuda(partial, use_pdl: bool = False):
    n = T.dynamic('n')
    h_ctas = T.const('h_ctas')
    mhc = T.const('mhc')
    partial: T.Tensor[(n, h_ctas, mhc), T.float32]
    mix_grad = T.empty((n, mhc), T.float32)
    with T.Kernel(T.ceildiv(n * mhc, 128), threads=128) as pid:
        if use_pdl:
            T.pdl_sync()
        total = T.alloc_fragment(128, T.float32)
        T.clear(total)
        for chunk in T.serial(h_ctas):
            for i in T.Parallel(128):
                index = pid * 128 + i
                if index < n * mhc:
                    total[i] += partial[index // mhc, chunk, index % mhc]
        for i in T.Parallel(128):
            index = pid * 128 + i
            if index < n * mhc:
                mix_grad[index // mhc, index % mhc] = total[i]
        if use_pdl:
            T.pdl_trigger()
    return mix_grad


def mhc_pre_apply_mix_bwd_cuda(
    o_grad,
    x,
    mix,
    x_grad,
    n_thr: int = 128,
    h_blk: int = 1024,
    use_pdl: bool = False,
    accumulate: bool = True,
):
    partial = _mhc_pre_apply_mix_bwd_partial_cuda(
        o_grad, x, mix, x_grad, n_thr=n_thr, h_blk=h_blk, use_pdl=use_pdl,
        accumulate=accumulate,
    )
    if partial.shape[1] == 1:
        return partial.squeeze(1)
    return _mhc_pre_apply_mix_bwd_reduce_cuda(partial, use_pdl=use_pdl)
