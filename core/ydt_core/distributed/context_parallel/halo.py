from typing import Any, cast

import torch
import torch.distributed as dist
import torch.nn.functional as F  # noqa: N812
from torch.distributed._functional_collectives import (
    all_gather_tensor,
    all_gather_tensor_autograd,
    wait_tensor,
)


class LeftHalo(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, width: int, group: dist.ProcessGroup
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rank = dist.get_rank(group)
        left = dist.get_global_rank(group, rank - 1) if rank > 0 else None
        right = (
            dist.get_global_rank(group, rank + 1)
            if rank + 1 < dist.get_world_size(group)
            else None
        )
        halo = x.new_zeros((width, *x.shape[1:]))
        ops = []
        if left is not None:
            ops.append(dist.P2POp(dist.irecv, halo, left, group))
        if right is not None:
            send = x[-width:].contiguous()
            ops.append(dist.P2POp(dist.isend, send, right, group))
        if ops:
            for request in dist.batch_isend_irecv(ops):
                request.wait()
        ctx.group = group
        ctx.left = left
        ctx.right = right
        ctx.width = width
        # The identity output keeps every rank in backward, including rank 0,
        # whose left halo is empty but whose tail receives remote gradients.
        return x, halo

    @staticmethod
    def backward(
        ctx: Any, grad_x: torch.Tensor, grad_halo: torch.Tensor
    ) -> tuple[torch.Tensor, None, None]:
        ops = []
        if ctx.left is not None:
            send_grad = grad_halo.contiguous()
            ops.append(dist.P2POp(dist.isend, send_grad, ctx.left, ctx.group))
        if ctx.right is not None:
            remote_grad = grad_x.new_empty((ctx.width, *grad_x.shape[1:]))
            ops.append(dist.P2POp(dist.irecv, remote_grad, ctx.right, ctx.group))
        if ops:
            for request in dist.batch_isend_irecv(ops):
                request.wait()
        grad_x = grad_x.clone()
        if ctx.right is not None:
            grad_x[-ctx.width :].add_(remote_grad)
        return grad_x, None, None


@torch.compiler.disable()  # type: ignore[misc, no-untyped-call]
def exchange_left_halo(
    x: torch.Tensor, width: int, group: dist.ProcessGroup
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather left context from preceding equal-length contiguous CP shards."""
    if width < 0:
        raise ValueError(f"Left halo width must be non-negative: width={width}")
    if width == 0:
        return x, x[:0]
    if width > x.shape[0]:
        # Wide contexts can span several ranks, including shards shorter than one tap.
        gather = all_gather_tensor_autograd if x.requires_grad else all_gather_tensor
        gathered = wait_tensor(gather(x.contiguous(), 0, group))  # type: ignore[no-untyped-call]
        start = dist.get_rank(group) * x.shape[0]
        halo = gathered[max(0, start - width) : start]
        halo = F.pad(halo, (0, 0) * (x.ndim - 1) + (width - halo.shape[0], 0))
        return gathered[start : start + x.shape[0]], halo
    return cast(
        "tuple[torch.Tensor, torch.Tensor]",
        LeftHalo.apply(x, width, group),  # type: ignore[no-untyped-call]
    )


@torch.compiler.disable()  # type: ignore[misc, no-untyped-call]
def prepare_left_halo(
    x: torch.Tensor,
    sequence_offsets: torch.Tensor,
    width: int,
    group: dist.ProcessGroup,
    *,
    padding_value: float = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return input, local packed offsets and shape-agnostic left context.

    Equal-length contiguous shards must be ordered by group rank. Context is
    [local_sequences, width, *x.shape[1:]]; only the first sequence can continue
    from the preceding rank. Tokens belonging to earlier sequences are masked.
    """
    length = x.shape[0]
    if length == 0:
        raise ValueError("Left halo requires non-empty equal-length token shards")
    start = dist.get_rank(group) * length
    offsets = sequence_offsets.cpu()
    first = int(torch.searchsorted(offsets, start, right=True)) - 1
    last = int(torch.searchsorted(offsets, start + length, right=False))
    local_offsets = (sequence_offsets[first : last + 1] - start).clamp(0, length)
    preceding_tokens = start - int(offsets[first])
    x, halo = exchange_left_halo(x, width, group)
    valid = torch.arange(width, device=x.device) >= width - preceding_tokens
    halo = halo.masked_fill(~valid.reshape((-1,) + (1,) * (x.ndim - 1)), padding_value)
    context = x.new_full(
        (local_offsets.numel() - 1, width, *x.shape[1:]), padding_value
    )
    context[0] = halo
    return x, local_offsets, context
