# flake8: noqa: N803, N806
# mypy: disable-error-code="misc,no-untyped-def,import-untyped"

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton


@triton.jit
def _repeat_interleave_with_default_kernel(
    input_ptr,
    cumsum_ptr,
    output_ptr,
    default_value: float,
    N: int,
    output_size,
    BLOCK_SIZE: tl.constexpr,
):
    tl.device_assert(N < (1 << 21))

    pid = tl.program_id(0)
    offs = (pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)).to(tl.int64)
    mask = offs < output_size

    # Binary search: find smallest i such that cumsum[i] > offs (upper bound).
    # cumsum[i] = repeats[0] + ... + repeats[i].
    # Element input[i] occupies output positions [cumsum[i-1], cumsum[i]).
    lo = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
    hi = tl.full([BLOCK_SIZE], N, dtype=tl.int64)

    # Unrolling makes Torch 2.13 repeatedly traverse shared SSA dependencies.
    # The supported N < 2**21 needs at most 21 upper-bound search steps.
    for _ in tl.range(21, loop_unroll_factor=1):
        mid = (lo + hi) >> 1
        mid_val = tl.load(cumsum_ptr + mid, mask=mid < N, other=output_size)
        go_right = mid_val <= offs
        lo = tl.where(go_right, mid + 1, lo)
        hi = tl.where(go_right, hi, mid)

    # lo = source index; lo >= N means this position is past sum(repeats) → default
    valid = lo < N
    values = tl.load(input_ptr + lo, mask=valid & mask, other=default_value)
    tl.store(output_ptr + offs, values, mask=mask)


@triton_op("ydt::fp8.repeat_interleave_with_default", mutates_args=())
def repeat_interleave_with_default(
    input: torch.Tensor,
    repeats: torch.Tensor,
    default: int,
    output_size: int,
) -> torch.Tensor:
    """Repeat each element by ``repeats`` and pad tail with ``default``.

    This is a GPU-friendly variant of ``torch.repeat_interleave`` for 1-D
    inputs with a fixed output length. Positions beyond ``sum(repeats)`` are
    filled with ``default`` instead of truncating the output shape.
    """
    assert input.ndim == 1 and repeats.ndim == 1
    assert input.shape[0] == repeats.shape[0]

    assert input.is_contiguous()
    assert repeats.is_contiguous()

    N = input.shape[0]
    assert N < (1 << 21)

    cumsum = repeats.cumsum(0)
    output = torch.empty(output_size, dtype=input.dtype, device=input.device)

    BLOCK_SIZE = 1024
    grid = (triton.cdiv(output_size, BLOCK_SIZE),)
    wrap_triton(_repeat_interleave_with_default_kernel)[grid](
        input,
        cumsum,
        output,
        default,
        N,
        output_size,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return output
