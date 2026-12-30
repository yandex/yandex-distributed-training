# flake8: noqa: F722
"""Compact GQSA dispatch with fake tensors and first-order autograd."""

import warnings
from typing import Any, cast

import torch
import triton
from jaxtyping import Float, Int32
from torch import Tensor

from ydt_core.device import has_cuda_capability

from ._kernels import (
    sparse_attention_backward_kernel,
    sparse_attention_forward_kernel,
)


@torch.library.custom_op("ydt::sparse_attention_fwd", mutates_args=())
def sparse_attention_fwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    routes: Tensor,
    ratio: int,
    softmax_scale: float,
) -> tuple[Tensor, Tensor]:
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    lse = torch.empty(q.shape[:2], dtype=torch.float32, device=q.device)
    if q.shape[0]:
        if not has_cuda_capability(9, 0):
            raise RuntimeError(
                "Triton sparse attention requires Hopper or newer (SM90+)"
            )
        group = q.shape[1] // k.shape[1]
        wide_fp32 = q.dtype == torch.float32 and q.shape[2] == 256  # noqa: PLR2004
        block_heads = min(
            16 if wide_fp32 else 64, max(16, triton.next_power_of_2(group))
        )
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        sparse_attention_forward_kernel[
            (q.shape[0], k.shape[1], triton.cdiv(group, block_heads))
        ](
            q,
            k,
            v,
            routes.contiguous(),
            out,
            lse,
            k.shape[0],
            routes.shape[1] - 3,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            q.shape[1],
            k.shape[1],
            q.shape[2],
            ratio,
            softmax_scale,
            int64_index_cast=q.numel() > 2**31,
            block_heads=block_heads,
        )
    return out, lse


@sparse_attention_fwd.register_fake
def _attention_fwd_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    routes: Tensor,
    ratio: int,
    softmax_scale: float,
) -> tuple[Tensor, Tensor]:
    return q.new_empty(q.shape), q.new_empty(q.shape[:2], dtype=torch.float32)


@torch.library.custom_op("ydt::sparse_attention_bwd", mutates_args=())
def sparse_attention_bwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    routes: Tensor,
    out: Tensor,
    lse: Tensor,
    grad: Tensor,
    ratio: int,
    softmax_scale: float,
) -> tuple[Tensor, Tensor, Tensor]:
    dq = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    dk = torch.zeros(k.shape, dtype=torch.float32, device=k.device)
    dv = torch.zeros(v.shape, dtype=torch.float32, device=v.device)
    if q.shape[0]:
        group = q.shape[1] // k.shape[1]
        wide_fp32 = q.dtype == torch.float32 and q.shape[2] == 256  # noqa: PLR2004
        block_heads = min(
            16 if wide_fp32 else 64, max(16, triton.next_power_of_2(group))
        )
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        sparse_attention_backward_kernel[
            (q.shape[0], k.shape[1], triton.cdiv(group, block_heads))
        ](
            q,
            k,
            v,
            routes.contiguous(),
            out.contiguous(),
            lse.contiguous(),
            grad.contiguous(),
            dq,
            dk,
            dv,
            k.shape[0],
            routes.shape[1] - 3,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            q.shape[1],
            k.shape[1],
            q.shape[2],
            ratio,
            softmax_scale,
            int64_index_cast=q.numel() > 2**31,
            block_heads=block_heads,
        )
    # Release the FP32 dK workspace before allocating the dV output.
    dk = dk.to(k.dtype)
    dv = dv.to(v.dtype)
    return dq, dk, dv


@sparse_attention_bwd.register_fake
def _attention_bwd_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    routes: Tensor,
    out: Tensor,
    lse: Tensor,
    grad: Tensor,
    ratio: int,
    softmax_scale: float,
) -> tuple[Tensor, Tensor, Tensor]:
    return q.new_empty(q.shape), k.new_empty(k.shape), v.new_empty(v.shape)


def _setup_context(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, ...]
) -> None:
    *tensors, ratio, softmax_scale = inputs
    ctx.save_for_backward(*tensors, *output)
    ctx.options = (ratio, softmax_scale)
    ctx.mark_non_differentiable(*output[1:])


def _backward(ctx: Any, grad: Tensor, _lse: Tensor) -> tuple[Any, ...]:
    dq, dk, dv = sparse_attention_bwd(*ctx.saved_tensors, grad, *ctx.options)
    return dq, dk, dv, None, None, None


sparse_attention_fwd.register_autograd(_backward, setup_context=_setup_context)


def sparse_attention(
    q: Float[Tensor, "q h d"],
    k: Float[Tensor, "c kh d"],
    v: Float[Tensor, "c kh d"],
    routes: Int32[Tensor, "q slots"],
    ratio: int,
    *,
    softmax_scale: float,
) -> Float[Tensor, "q h d"]:
    """Attend to packed block starts, valid counts and disjoint tails."""
    if (
        q.dtype not in (torch.bfloat16, torch.float16)
        or not q.dtype == k.dtype == v.dtype
    ):
        raise ValueError("Triton sparse attention requires matching BF16 or FP16 Q/K/V")
    if not q.shape[1] or q.shape[2] not in (32, 64, 128, 256):
        raise ValueError("Expected nonempty Q heads and head_dim 32, 64, 128 or 256")
    needs_backward = torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v))
    if needs_backward and torch.are_deterministic_algorithms_enabled():
        message = "Triton sparse attention backward is nondeterministic due to FP32 atomic accumulation"
        if not torch.is_deterministic_algorithms_warn_only_enabled():
            raise RuntimeError(message)
        warnings.warn(message, stacklevel=2)
    output, _ = sparse_attention_fwd(q, k, v, routes, ratio, softmax_scale)
    return cast("Tensor", output)
