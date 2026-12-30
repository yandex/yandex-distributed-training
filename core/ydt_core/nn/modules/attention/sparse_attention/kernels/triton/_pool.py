from typing import Any

import torch
import triton as tr
import triton.language as tl
from torch import Tensor


@tr.jit(do_not_specialize=["groups"])  # type: ignore[misc]
def _pool_keys(
    raw_key: tl.tensor,
    starts: tl.tensor,
    output: tl.tensor,
    groups: tl.tensor,
    dim: tl.constexpr,
    stride_token: tl.tensor,
    stride_dim: tl.tensor,
    stride_starts: tl.tensor,
    ratio: tl.constexpr,
    block: tl.constexpr,
) -> None:
    index = tl.program_id(0) * block + tl.arange(0, block)
    group, feature = index // dim, index % dim
    start = tl.load(starts + group * stride_starts, group < groups, other=0)
    # Match the FP32 addition order of the existing four-token PyTorch mean.
    pooled = tl.full((block,), 0, tl.float32)
    for token in tl.static_range(ratio):
        value = tl.load(
            raw_key + (start + token) * stride_token + feature * stride_dim,
            group < groups,
            other=0,
        ).to(tl.float32)
        pooled += value
    pooled /= ratio
    tl.store(output + index, pooled, group < groups)


class PoolKeys(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, raw_key: Tensor, block_starts: Tensor, ratio: int) -> Tensor:
        ctx.save_for_backward(block_starts)
        ctx.input_shape = raw_key.shape
        ctx.ratio = ratio
        output = raw_key.new_empty((block_starts.numel(), raw_key.shape[1]))
        if output.numel():
            _pool_keys[(tr.cdiv(output.numel(), 1024),)](
                raw_key,
                block_starts,
                output,
                output.shape[0],
                output.shape[1],
                *raw_key.stride(),
                block_starts.stride(0),
                ratio,
                1024,
            )
        return output

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None, None]:
        (starts,) = ctx.saved_tensors
        rows = starts[:, None] + torch.arange(ctx.ratio, device=grad.device)
        values = (grad.float() / ctx.ratio).to(grad.dtype)
        result = grad.new_zeros(ctx.input_shape)
        result[rows] = values[:, None, :]
        return result, None, None
