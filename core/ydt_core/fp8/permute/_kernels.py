# ruff: noqa: N803
# mypy: disable-error-code="misc,no-untyped-def"
import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 64}, num_warps=2),
        triton.Config({"BLOCK_SIZE": 64}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 128}, num_warps=2),
        triton.Config({"BLOCK_SIZE": 128}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 256}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=8),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=8),
    ],
    key=["H", "TOP_K"],
)
@triton.jit
def _unpermute_kernel(
    permuted_ptr,  # [num_permuted_tokens, H]
    inverse_offsets_ptr,  # [T, K], values in [0..T*K-1]
    probs_ptr,  # [T, K], the probabilities of the top_k expert scores
    out_ptr,  # [T, H]
    num_permuted_tokens,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    ROUND_TOP_K: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_PROBS: tl.constexpr,
):
    token_id = tl.program_id(0)

    hidden = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    hidden_mask = hidden < H

    topk_mask = tl.arange(0, ROUND_TOP_K) < TOP_K
    offsets = tl.load(
        inverse_offsets_ptr + token_id * TOP_K + tl.arange(0, ROUND_TOP_K),
        mask=topk_mask,
        other=num_permuted_tokens,
    )
    offsets_mask = (offsets < num_permuted_tokens) & topk_mask

    if HAS_PROBS:
        score = tl.load(
            probs_ptr + token_id * TOP_K + tl.arange(0, ROUND_TOP_K),
            mask=topk_mask,
            other=0.0,
        )
    else:
        score = 1.0

    permuted_ptr = (permuted_ptr + offsets[:, None] * H) + hidden[None, :]

    data = tl.load(
        permuted_ptr, mask=offsets_mask[:, None] & hidden_mask[None, :], other=0.0
    ).to(tl.float32)

    acc = score[:, None] * data

    acc = acc.sum(0)

    out_ptrs = out_ptr + token_id * H + hidden
    tl.store(out_ptrs, acc, mask=hidden_mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 64}, num_warps=2),
        triton.Config({"BLOCK_SIZE": 128}, num_warps=2),
        triton.Config({"BLOCK_SIZE": 128}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 256}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=8),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=8),
    ],
    key=["H"],
)
@triton.jit
def _repermute_kernel(
    x_ptr,
    inverse_offsets_ptr,
    probs_ptr,
    out_ptr,
    num_permuted_tokens,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_PROBS: tl.constexpr,
):
    """Scatter grad_output back to permuted positions, weighted by probs.

    For each (t, k): out_ptr[inv[t,k], :] = probs[t,k] * x_ptr[t, :]
    No atomics needed — inverse_offsets is bijective for valid entries.
    """
    token_id = tl.program_id(0)
    topk_id = tl.program_id(1)
    hidden_id = tl.program_id(2)

    inv = tl.load(inverse_offsets_ptr + token_id * TOP_K + topk_id)
    if inv >= num_permuted_tokens:
        return

    if HAS_PROBS:
        prob = tl.load(probs_ptr + token_id * TOP_K + topk_id)
    else:
        prob = 1.0

    hidden = hidden_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    hidden_mask = hidden < H

    grad_out = tl.load(x_ptr + token_id * H + hidden, mask=hidden_mask, other=0.0).to(
        tl.float32
    )
    tl.store((out_ptr + inv * H) + hidden, prob * grad_out, mask=hidden_mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 64}, num_warps=2),
        triton.Config({"BLOCK_SIZE": 128}, num_warps=2),
        triton.Config({"BLOCK_SIZE": 128}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 256}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=8),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=8),
    ],
    key=["H"],
)
@triton.jit
def _grad_probs_kernel(
    permuted_x_ptr,
    grad_output_ptr,
    inverse_offsets_ptr,
    grad_probs_ptr,
    num_permuted_tokens,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Compute grad_probs[t, k] = dot(permuted_x[inv[t,k], :], grad_output[t, :])."""
    t = tl.program_id(0)
    k = tl.program_id(1)

    inv = tl.load(inverse_offsets_ptr + t * TOP_K + k)
    if inv >= num_permuted_tokens:
        tl.store(grad_probs_ptr + t * TOP_K + k, 0.0)
        return

    grad_output_ptr += t * H
    acc = 0.0
    for h_start in range(0, H, BLOCK_SIZE):
        h = h_start + tl.arange(0, BLOCK_SIZE)
        h_mask = h < H

        px = tl.load(permuted_x_ptr + inv * H + h, mask=h_mask, other=0.0).to(
            tl.float32
        )
        go = tl.load(grad_output_ptr + h, mask=h_mask, other=0.0).to(tl.float32)
        acc += tl.sum(px * go)

    tl.store(grad_probs_ptr + t * TOP_K + k, acc)


@triton_op("ydt::fp8.unpermute", mutates_args=("out",))
def unpermute(
    permuted_x: torch.Tensor,
    inverse_offsets: torch.Tensor,
    probs: torch.Tensor | None,
    out: torch.Tensor,
) -> None:
    assert permuted_x.is_contiguous()
    assert out.is_contiguous()

    inverse_offsets = inverse_offsets.to(torch.int64)
    inverse_offsets = inverse_offsets.contiguous()
    if probs is not None:
        probs = probs.contiguous()

    assert out.shape[0] == inverse_offsets.shape[0]
    num_tokens = inverse_offsets.shape[0]
    hidden_dim = permuted_x.shape[1]
    top_k = inverse_offsets.shape[1]
    round_top_k = triton.next_power_of_2(top_k)

    def grid(meta):
        block_size = min(meta["BLOCK_SIZE"], hidden_dim)
        return (num_tokens, triton.cdiv(hidden_dim, block_size))

    wrap_triton(_unpermute_kernel)[grid](
        permuted_x,
        inverse_offsets,
        probs if probs is not None else inverse_offsets,
        out,
        num_permuted_tokens=permuted_x.shape[0],
        H=hidden_dim,
        TOP_K=top_k,
        ROUND_TOP_K=round_top_k,
        HAS_PROBS=probs is not None,
    )


@triton_op("ydt::fp8.repermute", mutates_args=("out",))
def repermute(
    x: torch.Tensor,
    inverse_offsets: torch.Tensor,
    probs: torch.Tensor | None,
    out: torch.Tensor,
    num_permuted_tokens: int,
) -> None:
    assert x.is_contiguous()
    assert out.is_contiguous()

    inverse_offsets = inverse_offsets.to(torch.int64)
    inverse_offsets = inverse_offsets.contiguous()
    if probs is not None:
        probs = probs.contiguous()

    assert x.shape[0] == inverse_offsets.shape[0]
    num_tokens, top_k = inverse_offsets.shape
    hidden_dim = x.shape[1]

    def grid(meta):
        return (num_tokens, top_k, triton.cdiv(hidden_dim, meta["BLOCK_SIZE"]))

    wrap_triton(_repermute_kernel)[grid](
        x,
        inverse_offsets,
        probs if probs is not None else inverse_offsets,
        out,
        num_permuted_tokens=num_permuted_tokens,
        H=hidden_dim,
        TOP_K=top_k,
        HAS_PROBS=probs is not None,
    )


@triton_op("ydt::fp8.grad_probs", mutates_args=("grad_probs",))
def grad_scores(
    permuted_x: torch.Tensor,
    grad_output: torch.Tensor,
    inverse_offsets: torch.Tensor,
    grad_probs: torch.Tensor,
    num_permuted_tokens: int,
) -> None:
    assert permuted_x.is_contiguous()
    assert grad_output.is_contiguous()
    assert grad_probs.is_contiguous()

    inverse_offsets = inverse_offsets.to(torch.int64)
    inverse_offsets = inverse_offsets.contiguous()

    num_tokens, top_k = inverse_offsets.shape
    hidden_dim = grad_output.shape[1]

    wrap_triton(_grad_probs_kernel)[(num_tokens, top_k)](
        permuted_x,
        grad_output,
        inverse_offsets,
        grad_probs,
        num_permuted_tokens=num_permuted_tokens,
        H=hidden_dim,
        TOP_K=top_k,
    )
