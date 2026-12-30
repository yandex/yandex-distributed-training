# flake8: noqa: F722
"""Map document-local top-k columns to packed keys and global KV addresses."""

import torch
import triton
import triton.language as tl
from beartype import beartype
from jaxtyping import Int32
from torch import Tensor

from ydt_core.jaxtyping import jaxtyped


@triton.jit(do_not_specialize=["prefix_start"])  # type: ignore[misc]
def _resolve_topk_kernel(  # type: ignore[no-untyped-def]
    indices,
    starts,
    lengths,
    key_offsets,
    doc_starts,
    prefix_start,
    slots: tl.constexpr,
    prefix_stride: tl.constexpr,
    block_size: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * block + tl.arange(0, block)
    offset = row * slots + col
    local = tl.load(indices + offset, mask=col < slots, other=-1)
    valid = (local >= 0) & (local < tl.load(lengths + row))
    packed = tl.load(key_offsets + row) + local
    start = (
        prefix_start
        + tl.load(doc_starts + row)
        + (local + 1) * prefix_stride
        - block_size
    )
    tl.store(indices + offset, tl.where(valid, packed, -1), mask=col < slots)
    tl.store(
        starts + offset,
        tl.where(valid, start, -block_size),
        mask=col < slots,
    )


@jaxtyped(typechecker=beartype)
def resolve_topk(
    indices: Int32[Tensor, "q s"],
    lengths: Int32[Tensor, " q"],
    key_offsets: Int32[Tensor, " q"],
    doc_starts: Int32[Tensor, " q"],
    *,
    prefix_start: int,
    prefix_stride: int,
    block_size: int,
) -> Int32[Tensor, "q s"]:
    """Replace local top-k columns in-place with packed indices and return block starts."""
    if not indices.numel():
        return torch.empty_like(indices)
    if indices.is_cuda:
        starts = torch.empty_like(indices)
        slots = indices.shape[1]
        block = min(256, triton.next_power_of_2(slots))
        with torch.cuda.device(indices.device):
            _resolve_topk_kernel[(indices.shape[0], triton.cdiv(slots, block))](
                indices,
                starts,
                lengths,
                key_offsets,
                doc_starts,
                prefix_start,
                slots,
                prefix_stride,
                block_size,
                block,
            )
        return starts

    valid = (indices >= 0) & (indices < lengths[:, None])
    packed = key_offsets[:, None] + indices
    starts = (
        prefix_start + doc_starts[:, None] + (indices + 1) * prefix_stride - block_size
    )
    indices.copy_(torch.where(valid, packed, -1))
    return torch.where(valid, starts, -block_size)
