# ruff: noqa: N803
# mypy: disable-error-code="no-untyped-def,misc"

from typing import Any

import torch
import triton
import triton.language as tl

from .quantization import ClipBounds, clip_branch


@triton.jit
def _merge(X, SLOTS, Y, K: tl.constexpr, H: tl.constexpr, B: tl.constexpr):
    t = tl.program_id(0)
    c = tl.program_id(1) * B + tl.arange(0, B)
    acc = tl.full((B,), 0, tl.float32)
    for j in tl.static_range(K):
        r = tl.load(SLOTS + t * K + j).to(tl.int64)
        acc += tl.load(X + r * H + c, c < H, 0.0).to(tl.float32)
    tl.store(Y + t.to(tl.int64) * H + c, acc, c < H)


def merge(dx: torch.Tensor, loc: torch.Tensor) -> torch.Tensor:
    t, k = loc.shape
    h = dx.shape[-1]
    out = dx.new_empty((t, h))
    _merge[(t, triton.cdiv(h, 512))](dx, loc, out, k, h, 512)
    return out


@triton.jit
def _finalize_grad(
    Y, LOC, W, G, DY, DW, H: tl.constexpr, K: tl.constexpr, GT, GH, B: tl.constexpr
):
    slot = tl.program_id(0)
    h = tl.arange(0, B)
    row = tl.load(LOC + slot).to(tl.int64)
    g = tl.load(G + (slot // K).to(tl.int64) * GT + h * GH, h < H, 0).to(tl.float32)
    w = tl.load(W + slot).to(tl.float32)
    y = tl.load(Y + row * H + h, h < H, 0).to(tl.float32)
    tl.store(DY + row * H + h, g * w, h < H)
    tl.store(DW + slot, tl.sum(g * y, 0))


@triton.jit
def _finalize(Y, SLOTS, P, OUT, H: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    t = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    acc = tl.full((B,), 0, tl.float32)
    for k in tl.static_range(K):
        row = tl.load(SLOTS + t * K + k).to(tl.int64)
        p = tl.load(P + t * K + k).to(tl.float32)
        v = tl.load(Y + row * H + col, col < H, 0).to(tl.float32)
        acc += v * p
    tl.store(OUT + t.to(tl.int64) * H + col, acc, col < H)


class WeightedSum(torch.autograd.Function):
    """Apply BF16 routing weights after down, accumulating all top-k slots in FP32."""

    @staticmethod
    def forward(
        ctx: Any, y: torch.Tensor, slots: torch.Tensor, p: torch.Tensor
    ) -> torch.Tensor:
        ctx.prob_dtype = p.dtype
        w = p.bfloat16()
        ctx.save_for_backward(y, slots, w)
        t, k = slots.shape
        h = y.shape[1]
        z = y.new_empty(t, h)
        _finalize[(t, triton.cdiv(h, 512))](
            y, slots, w, z, h, k, 512, enable_fp_fusion=False
        )
        return z

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor, None, torch.Tensor]:
        y, loc, w = ctx.saved_tensors
        assert (
            y.shape[0] == loc.numel()
            and y.is_contiguous()
            and w.is_contiguous()
            and loc.is_contiguous()
        )
        dy = torch.empty_like(y)
        dw = torch.empty_like(w, dtype=torch.float32)
        _finalize_grad[(loc.numel(),)](
            y,
            loc,
            w,
            g,
            dy,
            dw,
            y.shape[1],
            loc.shape[1],
            g.stride(0),
            g.stride(1),
            triton.next_power_of_2(y.shape[1]),
            num_warps=8,
        )
        return dy, None, dw.bfloat16().to(ctx.prob_dtype)


@triton.jit
def _swiglu_grad(
    Z,
    DY,
    DZ,
    n_elements,
    H: tl.constexpr,
    ACT_MIN: tl.constexpr,
    ACT_MAX: tl.constexpr,
    LINEAR_MIN: tl.constexpr,
    LINEAR_MAX: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    off = (i // H) * (2 * H) + i % H
    valid = i < n_elements
    x = tl.load(Z + off, valid, 0).to(tl.float32)
    y = tl.load(Z + off + H, valid, 0).to(tl.float32)
    dy = tl.load(DY + i, valid, 0).to(tl.float32)
    a = clip_branch(x, ACT_MIN, ACT_MAX)
    b = clip_branch(y, LINEAR_MIN, LINEAR_MAX)
    sig = tl.sigmoid(a)
    tl.store(DZ + off, tl.where(x == a, dy * b * sig * (1 + a * (1 - sig)), 0.0), valid)
    tl.store(DZ + off + H, tl.where(y == b, dy * a * sig, 0.0), valid)


def swiglu_grad(
    projected: torch.Tensor, grad: torch.Tensor, bounds: ClipBounds
) -> torch.Tensor:
    rows, hidden = grad.shape
    out = torch.empty_like(projected, dtype=torch.bfloat16)
    _swiglu_grad[(triton.cdiv(rows * hidden, 1024),)](
        projected,
        grad,
        out,
        rows * hidden,
        hidden,
        *bounds,
        1024,
        enable_fp_fusion=False,
    )
    return out
