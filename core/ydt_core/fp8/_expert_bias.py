# ruff: noqa: N803
# mypy: disable-error-code="no-untyped-def,misc,no-untyped-call"

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton


@triton.jit
def _bias_grad_partial_kernel(
    Grad,
    Experts,
    Probs,
    Partial,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    WEIGHTED: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    valid = (rows < ROWS) & (tl.load(Experts + rows, rows < ROWS, other=-1) >= 0)
    grad = tl.load(
        Grad + rows.to(tl.int64)[:, None] * COLS + cols[None, :],
        valid[:, None] & (cols[None, :] < COLS),
        other=0,
    ).to(tl.float32)
    if WEIGHTED:
        p = tl.load(Probs + rows, valid, other=0).to(tl.float32)
        grad *= p[:, None]
    result = tl.sum(grad, axis=0)
    tl.store(Partial + tl.program_id(0).to(tl.int64) * COLS + cols, result, cols < COLS)


@triton.jit
def _bias_grad_reduce_kernel(
    Partial,
    Offsets,
    Out,
    COLS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    expert = tl.program_id(0)
    start = tl.load(Offsets + expert - 1, expert > 0, other=0) // 128
    end = tl.load(Offsets + expert) // 128
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    result = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    for first in range(start, end, BLOCK_M):
        rows = first + tl.arange(0, BLOCK_M)
        result += tl.load(
            Partial + rows.to(tl.int64)[:, None] * COLS + cols[None, :],
            (rows[:, None] < end) & (cols[None, :] < COLS),
            other=0,
        )
    tl.store(
        Out + expert.to(tl.int64) * COLS + cols, tl.sum(result, axis=0), cols < COLS
    )


@triton_op("ydt::fp8.expert_bias_grad", mutates_args=())
def expert_bias_grad(
    grad: torch.Tensor,
    experts: torch.Tensor,
    offsets: torch.Tensor,
    bias: torch.Tensor,
    probs: torch.Tensor | None = None,
) -> torch.Tensor:
    rows, cols = grad.shape
    partial = torch.empty(
        (triton.cdiv(rows, 128), cols), dtype=torch.float32, device=grad.device
    )
    result = torch.empty_like(bias)
    if rows:
        wrap_triton(_bias_grad_partial_kernel)[
            (triton.cdiv(rows, 128), triton.cdiv(cols, 128))
        ](
            grad,
            experts,
            probs,
            partial,
            rows,
            cols,
            probs is not None,
            128,
            128,
        )
    wrap_triton(_bias_grad_reduce_kernel)[(bias.shape[0], triton.cdiv(cols, 128))](
        partial,
        offsets,
        result,
        cols,
        32,
        128,
    )
    return result
