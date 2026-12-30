"""Autograd and compilation adapters for the pinned TileKernels mHC primitives."""
# ruff: noqa: PLC0415, PLR2004

from __future__ import annotations

import math
from typing import Any, cast

import torch


def validate_streams(x: torch.Tensor) -> None:
    if not x.is_cuda or x.dtype != torch.bfloat16:
        raise ValueError(
            "TileLang mHC requires CUDA BF16 streams; use mhc_impl='torch' otherwise"
        )
    if (
        x.ndim != 3
        or x.shape[1] not in (2, 4, 8)
        or x.shape[2] <= 0
        or x.shape[2] % 128
    ):
        raise ValueError(
            "TileLang mHC requires 2, 4, or 8 streams and hidden size divisible by 128"
        )


def _validate_mixes(mixes: torch.Tensor) -> None:
    if not mixes.is_cuda or mixes.dtype != torch.float32 or mixes.ndim != 2:
        raise ValueError("TileLang mHC requires 2D CUDA FP32 mixing coefficients")


@torch.library.custom_op("ydt::mhc_collapse_fwd", mutates_args=())
def _collapse_fwd(x: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
    from .pre_apply_mix_cuda import mhc_pre_apply_mix_fwd_cuda

    output = x.new_empty(x.shape[0], x.shape[2])
    if x.shape[0]:
        mhc_pre_apply_mix_fwd_cuda(
            x, mix, output, n_thr=64, h_blk=math.gcd(1024, x.shape[-1])
        )
    return output


@_collapse_fwd.register_fake
def _collapse_fwd_fake(x: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
    return x.new_empty(x.shape[0], x.shape[2])


@torch.library.custom_op("ydt::mhc_collapse_bwd", mutates_args=())
def _collapse_bwd(
    x: torch.Tensor, mix: torch.Tensor, grad: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    from .pre_apply_mix_cuda import mhc_pre_apply_mix_bwd_cuda

    # This op owns the complete collapse contribution: no zero-fill/readback needed.
    dx = torch.empty_like(x)
    dm = torch.empty_like(mix)
    if x.shape[0]:
        # Warp-local reductions need different tile sizes as stream count grows.
        dm = mhc_pre_apply_mix_bwd_cuda(
            grad,
            x,
            mix,
            dx,
            n_thr=64 if x.shape[1] == 2 else 128,
            h_blk=math.gcd(1024 if x.shape[1] == 2 else 512, x.shape[-1]),
            accumulate=False,
        )
    return dx, dm


@_collapse_bwd.register_fake
def _collapse_bwd_fake(
    x: torch.Tensor, mix: torch.Tensor, grad: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(mix)


class _Collapse(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
        x, mix = x.contiguous(), mix.contiguous()
        ctx.save_for_backward(x, mix)
        return cast("torch.Tensor", _collapse_fwd(x, mix))

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, mix = ctx.saved_tensors
        return cast(
            "tuple[torch.Tensor, torch.Tensor]",
            _collapse_bwd(x, mix, grad.contiguous()),
        )


def collapse(x: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
    validate_streams(x)
    return cast("torch.Tensor", _Collapse.apply(x, mix))  # type: ignore[no-untyped-call]


@torch.library.custom_op("ydt::mhc_post_fwd", mutates_args=())
def _post_fwd(
    residual: torch.Tensor,
    x: torch.Tensor,
    post: torch.Tensor,
    combination: torch.Tensor,
) -> torch.Tensor:
    from .post_cuda import mhc_post_fwd_cuda

    output = torch.empty_like(residual)
    if residual.shape[0]:
        block = math.gcd(1024, x.shape[-1])
        mhc_post_fwd_cuda(
            combination,
            residual,
            post,
            x,
            output,
            n_thr=128,
            h_blk=block,
            vec=math.gcd(8, block // 128),
        )
    return output


@_post_fwd.register_fake
def _post_fwd_fake(
    residual: torch.Tensor,
    x: torch.Tensor,
    post: torch.Tensor,
    combination: torch.Tensor,
) -> torch.Tensor:
    return torch.empty_like(residual)


@torch.library.custom_op("ydt::mhc_post_bwd", mutates_args=())
def _post_bwd(
    residual: torch.Tensor,
    x: torch.Tensor,
    post: torch.Tensor,
    combination: torch.Tensor,
    grad: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from .post_cuda import mhc_post_bwd_cuda

    if not residual.shape[0]:
        return (
            torch.empty_like(residual),
            torch.empty_like(x),
            torch.empty_like(post),
            torch.empty_like(combination),
        )
    dc, dr, dp, dx = mhc_post_bwd_cuda(
        grad,
        combination,
        residual,
        post,
        x,
        n_thr=64,
        h_blk=math.gcd(512, x.shape[-1]),
    )
    return dr, dx, dp, dc


@_post_bwd.register_fake
def _post_bwd_fake(
    residual: torch.Tensor,
    x: torch.Tensor,
    post: torch.Tensor,
    combination: torch.Tensor,
    grad: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(residual),
        torch.empty_like(x),
        torch.empty_like(post),
        torch.empty_like(combination),
    )


class _Post(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        residual: torch.Tensor,
        x: torch.Tensor,
        post: torch.Tensor,
        combination: torch.Tensor,
    ) -> torch.Tensor:
        residual, x, post, combination = (
            value.contiguous() for value in (residual, x, post, combination)
        )
        ctx.save_for_backward(residual, x, post, combination)
        return cast("torch.Tensor", _post_fwd(residual, x, post, combination))

    @staticmethod
    def backward(
        ctx: Any, grad: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        residual, x, post, combination = ctx.saved_tensors
        return cast(
            "tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]",
            _post_bwd(residual, x, post, combination, grad.contiguous()),
        )


def post(
    residual: torch.Tensor,
    x: torch.Tensor,
    mix: torch.Tensor,
    combination: torch.Tensor,
) -> torch.Tensor:
    validate_streams(residual)
    if x.dtype != torch.bfloat16:
        raise ValueError("TileLang mHC requires BF16 sublayer outputs")
    return cast("torch.Tensor", _Post.apply(residual, x, mix, combination))  # type: ignore[no-untyped-call]


@torch.library.custom_op("ydt::mhc_split_fwd", mutates_args=())
def _split_fwd(
    mixes: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    eps: float,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from .pre_split_mixes_cuda import mhc_pre_split_mixes_fwd_cuda
    from .sinkhorn_cuda import mhc_sinkhorn_fwd_cuda

    n = mixes.shape[0]
    # The predictor emits S * (S + 2) coefficients, so width + 1 = (S + 1)**2.
    streams = math.isqrt(mixes.shape[1] + 1) - 1
    pre, post = mixes.new_empty(n, streams), mixes.new_empty(n, streams)
    logits = mixes.new_empty(n, streams, streams)
    combination = torch.empty_like(logits)
    if n:
        mhc_pre_split_mixes_fwd_cuda(
            mixes,
            scale,
            base,
            pre,
            post,
            logits.flatten(1),
            2.0,
            eps,
            token_block_size=32,
        )
        mhc_sinkhorn_fwd_cuda(logits, combination, iterations, eps, token_block_size=8)
    return pre, post, logits, combination


@_split_fwd.register_fake
def _split_fwd_fake(
    mixes: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    eps: float,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = mixes.shape[0]
    streams = math.isqrt(mixes.shape[1] + 1) - 1
    return (
        mixes.new_empty(n, streams),
        mixes.new_empty(n, streams),
        mixes.new_empty(n, streams, streams),
        mixes.new_empty(n, streams, streams),
    )


@torch.library.custom_op("ydt::mhc_split_bwd", mutates_args=())
def _split_bwd(
    mixes: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    post: torch.Tensor,
    logits: torch.Tensor,
    grad_pre: torch.Tensor,
    grad_post: torch.Tensor,
    grad_combination: torch.Tensor,
    eps: float,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from .pre_split_mixes_cuda import (
        mhc_pre_split_mixes_bwd_cuda,
        mhc_pre_split_mixes_bwd_reduce_cuda,
    )
    from .sinkhorn_cuda import mhc_sinkhorn_bwd_cuda

    dm, ds, db = (
        torch.empty_like(mixes),
        torch.zeros_like(scale),
        torch.zeros_like(base),
    )
    if mixes.shape[0]:
        blocks = torch.cuda.get_device_properties(mixes.device).multi_processor_count
        ds_partial, db_partial = (
            scale.new_empty(blocks, 3),
            base.new_empty(blocks, base.numel()),
        )
        dl = torch.empty_like(logits)
        mhc_sinkhorn_bwd_cuda(
            grad_combination, logits, dl, iterations, eps, token_block_size=8
        )
        mhc_pre_split_mixes_bwd_cuda(
            grad_pre,
            grad_post,
            dl.flatten(1),
            mixes,
            post,
            scale,
            base,
            dm,
            ds_partial,
            db_partial,
            2.0,
            token_block_size=32,
        )
        mhc_pre_split_mixes_bwd_reduce_cuda(
            ds_partial, db_partial, ds, db, num_sms=blocks
        )
    return dm, ds, db


@_split_bwd.register_fake
def _split_bwd_fake(
    mixes: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    post: torch.Tensor,
    logits: torch.Tensor,
    grad_pre: torch.Tensor,
    grad_post: torch.Tensor,
    grad_combination: torch.Tensor,
    eps: float,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(mixes), torch.empty_like(scale), torch.empty_like(base)


class _Split(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        mixes: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
        eps: float,
        iterations: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mixes, scale, base = (value.contiguous() for value in (mixes, scale, base))
        pre, post, logits, combination = _split_fwd(mixes, scale, base, eps, iterations)
        ctx.save_for_backward(mixes, scale, base, post, logits)
        ctx.eps, ctx.iterations = eps, iterations
        return pre, post, combination

    @staticmethod
    def backward(
        ctx: Any,
        grad_pre: torch.Tensor,
        grad_post: torch.Tensor,
        grad_combination: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None]:
        mixes, scale, base, post, logits = ctx.saved_tensors
        dm, ds, db = _split_bwd(
            mixes,
            scale,
            base,
            post,
            logits,
            grad_pre.contiguous(),
            grad_post.contiguous(),
            grad_combination.contiguous(),
            ctx.eps,
            ctx.iterations,
        )
        return dm, ds, db, None, None


def split_mixes(
    mixes: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    eps: float,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _validate_mixes(mixes)
    if mixes.shape[-1] not in (8, 24, 80):
        raise ValueError(
            "TileLang mHC expects S * (S + 2) coefficients for S in (2, 4, 8)"
        )
    return cast(
        "tuple[torch.Tensor, torch.Tensor, torch.Tensor]",
        _Split.apply(mixes, scale, base, eps, iterations),  # type: ignore[no-untyped-call]
    )


@torch.library.custom_op("ydt::mhc_head_fwd", mutates_args=())
def _head_fwd(
    mixes: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, eps: float
) -> torch.Tensor:
    from .head_compute_mix_cuda import mhc_head_compute_mix_fwd_cuda

    output = torch.empty_like(mixes)
    if mixes.shape[0]:
        mhc_head_compute_mix_fwd_cuda(mixes, scale, base, output, eps)
    return output


@_head_fwd.register_fake
def _head_fwd_fake(
    mixes: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, eps: float
) -> torch.Tensor:
    return torch.empty_like(mixes)


@torch.library.custom_op("ydt::mhc_head_bwd", mutates_args=())
def _head_bwd(
    mixes: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, grad: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from .head_compute_mix_cuda import mhc_head_compute_mix_bwd_cuda

    dm, ds, db = (
        torch.empty_like(mixes),
        torch.zeros_like(scale),
        torch.zeros_like(base),
    )
    if mixes.shape[0]:
        blocks = min(
            torch.cuda.get_device_properties(mixes.device).multi_processor_count,
            math.ceil(mixes.shape[0] / 32),
        )
        ds_partial, db_partial = (
            scale.new_empty(blocks, 1),
            base.new_empty(blocks, base.numel()),
        )
        mhc_head_compute_mix_bwd_cuda(
            grad,
            mixes,
            scale,
            base,
            dm,
            ds_partial,
            db_partial,
            blocks,
            # Two streams have only 64 elements per tile. Extra threads would
            # replicate the loop that writes both fragments and global memory.
            n_thr=min(128, 32 * mixes.shape[1]),
        )
        ds, db = ds_partial.sum(0), db_partial.sum(0)
    return dm, ds, db


@_head_bwd.register_fake
def _head_bwd_fake(
    mixes: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, grad: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(mixes), torch.empty_like(scale), torch.empty_like(base)


class _HeadMix(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        mixes: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        mixes, scale, base = (value.contiguous() for value in (mixes, scale, base))
        ctx.save_for_backward(mixes, scale, base)
        return cast("torch.Tensor", _head_fwd(mixes, scale, base, eps))

    @staticmethod
    def backward(
        ctx: Any, grad: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        mixes, scale, base = ctx.saved_tensors
        dm, ds, db = _head_bwd(mixes, scale, base, grad.contiguous())
        return dm, ds, db, None


def head_mix(
    mixes: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, eps: float
) -> torch.Tensor:
    _validate_mixes(mixes)
    return cast("torch.Tensor", _HeadMix.apply(mixes, scale, base, eps))  # type: ignore[no-untyped-call]
