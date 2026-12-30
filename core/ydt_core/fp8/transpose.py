# mypy: disable-error-code="no-untyped-def,misc,no-untyped-call"

"""Tiled batched transpose of the last two dimensions."""

import torch
import triton
import triton.language as tl
from torch.library import wrap_triton


@triton.jit
def _transpose_last_two_dims_kernel(
    input_ptr,
    output_ptr,
    rows,
    cols,
    row_block_size: tl.constexpr,
    col_block_size: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    row_idx = tl.program_id(1)
    col_idx = tl.program_id(2)

    row_start = row_idx * row_block_size
    col_start = col_idx * col_block_size

    i = tl.arange(0, row_block_size)[:, None]
    j = tl.arange(0, col_block_size)[None, :]
    mask = (row_start + i < rows) & (col_start + j < cols)

    # Advance pointers by large scalar base offsets (int64) to avoid int32 overflow
    input_ptr += batch_idx.to(tl.int64) * cols * rows
    input_ptr += row_idx.to(tl.int64) * row_block_size * cols
    output_ptr += batch_idx.to(tl.int64) * rows * cols
    output_ptr += col_idx.to(tl.int64) * col_block_size * rows

    input_offsets = i * cols + (col_start + j)
    input_block = tl.load(input_ptr + input_offsets, mask=mask, other=0.0)

    output_offsets = j * rows + (row_start + i)
    tl.store(output_ptr + output_offsets, input_block, mask=mask)


def transpose_contiguous_into(inp: torch.Tensor, out: torch.Tensor) -> None:
    rows, cols = inp.shape[-2:]
    assert inp.is_contiguous() and out.is_contiguous()
    assert inp.numel() == out.numel()
    if inp.numel() == 0:
        return
    grid = (
        inp.numel() // (rows * cols),
        triton.cdiv(rows, 128),
        triton.cdiv(cols, 128),
    )
    wrap_triton(_transpose_last_two_dims_kernel)[grid](
        inp,
        out,
        rows,
        cols,
        row_block_size=128,
        col_block_size=128,
        num_warps=8,
        num_stages=3,
    )


def transpose_contiguous(inp: torch.Tensor) -> torch.Tensor:
    transposed = inp.mT
    if transposed.is_contiguous() or not inp.is_cuda or not inp.is_contiguous():
        return transposed.contiguous()
    out = torch.empty_like(transposed, memory_format=torch.contiguous_format)
    transpose_contiguous_into(inp, out)
    return out
