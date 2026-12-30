# ruff: noqa: N803
# mypy: disable-error-code="misc,no-untyped-call,no-untyped-def"
# fmt: off

from typing import cast

import torch
import triton
import triton.language as tl


@triton.jit
def _router_stats_kernel(
    logits,
    indices,
    padding_mask,
    partial_probs,
    partial_counts,
    T,
    E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    tile = tl.program_id(0)
    rows = tile * BLOCK_M + tl.arange(0, BLOCK_M)
    experts = tl.arange(0, BLOCK_E)
    valid = rows < T
    if HAS_MASK:
        valid &= ~tl.load(padding_mask + rows, mask=rows < T, other=True)
    values = tl.load(
        logits + rows[:, None] * E + experts[None, :],
        mask=(rows[:, None] < T) & (experts[None, :] < E),
        other=-float("inf"),
    ).to(tl.float32)
    probabilities = tl.softmax(values, dim=1, keep_dims=True)
    prob_sum = tl.sum(tl.where(valid[:, None], probabilities, 0.0), axis=0)
    slots = tl.arange(0, BLOCK_K)
    route_mask = valid[:, None] & (slots[None, :] < K)
    selected = tl.load(
        indices + rows[:, None] * K + slots[None, :],
        mask=route_mask,
        other=0,
    ).to(tl.int32)
    counts = tl.histogram(
        selected.reshape((BLOCK_M * BLOCK_K,)),
        BLOCK_E,
        mask=route_mask.reshape((BLOCK_M * BLOCK_K,)),
    )
    tl.store(partial_probs + tile * E + experts, prob_sum, mask=experts < E)
    tl.store(partial_counts + tile * E + experts, counts, mask=experts < E)


@triton.jit
def _router_stats_backward_kernel(
    logits,
    padding_mask,
    grad_prob_sum,
    grad_logits,
    T,
    E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_E: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    experts = tl.arange(0, BLOCK_E)
    valid = rows < T
    if HAS_MASK:
        valid &= ~tl.load(padding_mask + rows, mask=rows < T, other=True)
    offsets = rows[:, None] * E + experts[None, :]
    mask = (rows[:, None] < T) & (experts[None, :] < E)
    values = tl.load(logits + offsets, mask=mask, other=-float("inf")).to(tl.float32)
    probabilities = tl.softmax(values, dim=1, keep_dims=True)
    grad = tl.load(grad_prob_sum + experts, mask=experts < E, other=0.0)
    dot = tl.sum(probabilities * grad[None, :], axis=1)
    result = probabilities * (grad[None, :] - dot[:, None])
    tl.store(grad_logits + offsets, tl.where(valid[:, None], result, 0.0), mask=mask)


class _RouterStats(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, indices, padding_mask):
        num_tokens, num_experts = logits.shape
        top_k = indices.shape[1]
        block_e = triton.next_power_of_2(num_experts)
        block_m = min(32, max(1, 4096 // block_e))
        num_tiles = triton.cdiv(num_tokens, block_m)
        partial_probs = torch.empty((num_tiles, num_experts), device=logits.device, dtype=torch.float32)
        partial_counts = torch.empty_like(partial_probs, dtype=torch.int32)
        _router_stats_kernel[(num_tiles,)](
            logits,
            indices,
            padding_mask,
            partial_probs,
            partial_counts,
            num_tokens,
            E=num_experts,
            K=top_k,
            BLOCK_M=block_m,
            BLOCK_E=block_e,
            BLOCK_K=triton.next_power_of_2(top_k),
            HAS_MASK=padding_mask is not None,
        )
        counts = partial_counts.sum(dim=0, dtype=torch.int32)
        ctx.save_for_backward(logits, padding_mask)
        ctx.mark_non_differentiable(counts)
        ctx.set_materialize_grads(False)
        return partial_probs.sum(dim=0), counts

    @staticmethod
    def backward(ctx, grad_prob_sum, _grad_counts):
        if grad_prob_sum is None:
            return None, None, None
        logits, padding_mask = ctx.saved_tensors
        num_tokens, num_experts = logits.shape
        grad_logits = torch.empty_like(logits)
        _router_stats_backward_kernel[(triton.cdiv(num_tokens, 4),)](
            logits,
            padding_mask,
            grad_prob_sum.contiguous(),
            grad_logits,
            num_tokens,
            E=num_experts,
            BLOCK_M=4,
            BLOCK_E=triton.next_power_of_2(num_experts),
            HAS_MASK=padding_mask is not None,
        )
        return grad_logits, None, None


def sonic_router_stats(
    logits: torch.Tensor,
    indices: torch.Tensor,
    padding_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute differentiable full-softmax sums and counts from Sonic's routes.

    Padding affects statistics only; padded tokens still execute their routes.
    Tile-local reductions avoid contended atomics across all input tokens.
    """
    return cast(
        "tuple[torch.Tensor, torch.Tensor]",
        _RouterStats.apply(
            logits.contiguous(),
            indices.contiguous(),
            padding_mask.contiguous() if padding_mask is not None else None,
        ),
    )
