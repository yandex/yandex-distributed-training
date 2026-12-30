import torch
import triton
from torch import Tensor

from ._routing_kernels import _pack_routes


@torch.library.custom_op("ydt::pack_sparse_attention_routes", mutates_args=())
def pack_routes(starts: Tensor, tails: Tensor, lengths: Tensor) -> Tensor:
    """Pack valid block starts in input order, followed by padding and tail metadata."""
    rows, slots = starts.shape
    width = max(1, slots)
    output = starts.new_empty((rows, width + 3))
    if rows:
        _pack_routes[(rows,)](
            starts,
            tails,
            lengths,
            output,
            *starts.stride(),
            tails.stride(0),
            lengths.stride(0),
            slots,
            width,
            triton.next_power_of_2(min(width, 1024)),
        )
    return output


@pack_routes.register_fake
def _pack_routes_fake(starts: Tensor, tails: Tensor, lengths: Tensor) -> Tensor:
    width = torch.sym_max(1, starts.shape[1])  # type: ignore[no-untyped-call]
    return starts.new_empty((starts.shape[0], width + 3))
