from __future__ import annotations

import torch
import triton
from torch import Tensor

from ._routing_kernels import (
    _sort_routes,
    delta_kernel,
    prepare_groups,
)

MASK_GROUP_SIZE = 64


def sort_routes(indices: Tensor) -> Tensor:
    """Sort valid group starts in a copy; preserve counts/tails and fill unused slots with -1."""
    routes = torch.empty(indices.shape, device=indices.device, dtype=indices.dtype)
    topk = indices.shape[1] - 3
    _sort_routes[(indices.shape[0],)](
        indices,
        routes,
        *indices.stride(),
        topk,
        triton.next_power_of_2(topk),
        num_warps=1,
    )
    return routes


def can_pack_routes(group: int, kv_tokens: int) -> bool:
    limit: int = torch.iinfo(torch.int32).max // triton.next_power_of_2(group)
    return kv_tokens < limit


def prepare_merge(
    routes: Tensor, group: int, kv_tokens: int, span: int, *, sm90: bool
) -> tuple[Tensor, Tensor, Tensor]:
    """Prepare the union of complete K/V group starts for a query tile.

    Bit i of a start's mask selects query i within the tile. The two
    rows from ``_pack_rows`` share the group at 4, so it is loaded once::

        absolute start     0   4   8
        q0                 x   x   .
        q1                 .   x   x
        mask (q1 q0)      01  11  10

    The result is ``(starts, masks, counts)``. Only the first ``counts[tile]``
    entries are valid (three here). Tails stay in the original routes.
    Only the bitonic path fills the buffers here. Both CuTe backends
    launch their merge on the attention stream.
    """
    n, topk = routes.shape[0], routes.shape[1] - 3
    ng = triton.cdiv(n, group)
    width = group * topk
    bitonic = not sm90 and group < MASK_GROUP_SIZE and not span
    if bitonic and not can_pack_routes(group, kv_tokens):
        raise ValueError("K/V length exceeds int32 route packing capacity")
    # SM90 indexes the global route buffers with 64-bit offsets.
    if not sm90 and ng * width > 2**31:
        raise ValueError("Merged route offsets must fit in int32")

    starts = routes.new_empty((ng, width))
    counts = routes.new_empty((ng,))
    words = triton.cdiv(group, MASK_GROUP_SIZE)
    bits = routes.new_empty(
        (ng * words, width // words),
        dtype=torch.int64 if group >= MASK_GROUP_SIZE else torch.int32,
    )
    if not bitonic:
        return starts, bits, counts
    prepare_groups[(ng,)](
        routes,
        starts,
        bits,
        counts,
        n,
        topk,
        group,
        triton.next_power_of_2(topk),
        triton.next_power_of_2(group),
        # Four warps spill heavily when merging 16 rows of 2048 indices.
        num_warps=16 if topk == 2048 else 4,  # noqa: PLR2004
    )
    return starts, bits, counts


def softmax_delta(output: Tensor, grad: Tensor) -> Tensor:
    """Compute sum(output * grad, dim=-1) in FP32."""
    n, h, d = output.shape
    delta = torch.empty((n, h), device=output.device, dtype=torch.float32)
    delta_kernel[(triton.cdiv(n * h, 16),)](
        output,
        grad,
        delta,
        h,
        d,
        *output.stride(),
        *grad.stride(),
        triton.next_power_of_2(d),
        n * h,
        int64_index_cast=output.numel() > 2**31,
        num_warps=4,
    )
    return delta
