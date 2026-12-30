# Copyright (c) 2025, Tri Dao.
# Modified by YANDEX LLC.
# ruff: noqa
# mypy: disable-error-code="no-untyped-call,no-untyped-def"

from ..primitives.launch import compile_gemm
from functools import partial
import torch
import cutlass.cute as cute
from cutlass import Float32

SF_DTYPE_TO_VEC_SIZE = {torch.float8_e8m0fnu: 32, torch.float8_e4m3fn: 16}


def compile_gemm_kernel(
    GemmCls,
    a_dtype,
    tile_shape_mn,
    cluster_shape_mnk,
    pingpong,
    persistent,
    gather_A,
    is_dynamic_persistent,
    device_capacity,
    mA,
    mB,
    mD,
    mC,
    epi_args,
    scheduler_args,
    varlen_args,
    post_init=None,
    mSFA=None,
    mSFB=None,
    use_tma_gather=False,
    concat_layout=None,
    num_warps=None,
    sf_vec_size=None,
):
    """Build GemmCls instance, apply SM90 partial, and cute.compile with TVM-FFI."""
    if device_capacity[0] != 9:
        raise ValueError("Sonic FP8 kernels require SM90")
    GemmCls = partial(GemmCls, pingpong=pingpong, is_persistent=persistent)
    gemm_obj = GemmCls(
        Float32,
        a_dtype,
        tile_shape_mn,
        cluster_shape_mnk,
        gather_A=gather_A,
        concat_layout=concat_layout,
    )
    if post_init:
        post_init(gemm_obj)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    sf_args = () if device_capacity[0] in (8, 12) else (mSFA, mSFB)
    return compile_gemm(
        cute.compile,
        gemm_obj,
        mA,
        mB,
        mD,
        mC,
        epi_args,
        scheduler_args,
        varlen_args,
        stream,
        *sf_args,
        options="--enable-tvm-ffi",
    )
