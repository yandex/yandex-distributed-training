# ruff: noqa: N803

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

_FLOAT4_HEAD_DIMS = (128, 256)


def finalize_gradient(grad: Tensor, dtype: torch.dtype, *, head_major: bool) -> Tensor:
    """Restore token and feature order while casting the FP32 dK or dV workspace.

    Each thread adds four adjacent floats. The features in those slots
    depend on how the MMA result is distributed across threads::

        workspace slot       0  1  2  3 | 4  5   6   7
        SM90  [H, S, D]      0  1  8  9 | 4  5  12  13
        SM100 [S, H, D]      0  1  8  9 | 2  3  10  11
    """
    if grad.shape[-1] not in _FLOAT4_HEAD_DIMS:
        return grad.to(dtype)
    out = torch.empty_like(grad, dtype=dtype)
    _finalize_gradient[(triton.cdiv(grad.numel(), 1024),)](
        grad,
        out,
        grad.numel() - 1,
        *grad.shape,
        head_major,
        1024,
        int64_index_cast=grad.numel() > 2**31,
    )
    return out


@triton.jit(do_not_specialize=["LAST", "S"])  # type: ignore[misc]
def _finalize_gradient(
    Grad: tl.tensor,
    Out: tl.tensor,
    LAST: tl.tensor,
    S: tl.tensor,
    H: tl.constexpr,
    D: tl.constexpr,
    HEAD_MAJOR: tl.constexpr,
    BLOCK: tl.constexpr,
    int64_index_cast: tl.constexpr,
) -> None:
    index_dtype: tl.constexpr = tl.int64 if int64_index_cast else tl.int32
    x = tl.program_id(0).to(index_dtype) * BLOCK + tl.arange(0, BLOCK)
    if HEAD_MAJOR:
        # WGMMA accumulates [heads, tokens, D] and swaps feature bits 1 and 3.
        y = (x // D % H * S + x // (D * H)) * D + x % D
        source = (y & ~10) | ((y & 2) << 2) | ((y & 8) >> 2)
    else:
        # SM100 keeps token order and rotates bits 1:3 for float4 atomics.
        source = (x & ~14) | ((x & 6) << 1) | ((x & 8) >> 2)
    grad = tl.load(Grad + source, x <= LAST, other=0)
    tl.store(Out + x, grad, x <= LAST)
