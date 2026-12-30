# ruff: noqa: N803, PLR2004
# mypy: disable-error-code="misc,no-untyped-call,no-untyped-def"
# fmt: off

"""Optimized routing kernels shared by experimental MoE backends."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

_MAX_EXPERTS = 4096


@triton.jit
def _topk_softmax_lbl_stats_kernel(
    logits,
    topk_idx,
    topk_probs,
    topk_full_probs,
    prob_sum,
    token_counts_i32,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    token = tl.program_id(0)
    offs = tl.arange(0, BLOCK_E)
    mask = offs < E
    vals = tl.load(
        logits + token * E + offs,
        mask=mask,
        other=-3.4028234663852886e38,
    ).to(tl.float32)

    full_m = tl.max(vals, axis=0)
    full_exp = tl.where(mask, tl.exp(vals - full_m), 0.0)
    full_denom = tl.sum(full_exp, axis=0)
    tl.atomic_add(prob_sum + offs, full_exp / full_denom, sem="relaxed", mask=mask)

    koffs = tl.arange(0, BLOCK_K)
    selected_vals = tl.full((BLOCK_K,), -3.4028234663852886e38, tl.float32)
    selected_idx = tl.zeros((BLOCK_K,), tl.int64)
    work = vals
    for slot in tl.static_range(0, TOP_K):
        value = tl.max(work, axis=0)
        index = tl.argmax(work, axis=0)
        selected_vals = tl.where(koffs == slot, value, selected_vals)
        selected_idx = tl.where(koffs == slot, index, selected_idx)
        work = tl.where(offs == index, -3.4028234663852886e38, work)

    selected_mask = koffs < TOP_K
    selected_m = tl.max(tl.where(selected_mask, selected_vals, -3.4028234663852886e38), axis=0)
    selected_exp = tl.where(selected_mask, tl.exp(selected_vals - selected_m), 0.0)
    selected_denom = tl.sum(selected_exp, axis=0)
    moe_probs = selected_exp / selected_denom
    selected_full_probs = selected_exp * (tl.exp(selected_m - full_m) / full_denom)
    base_offset = token * TOP_K + koffs
    tl.store(topk_idx + base_offset, selected_idx, mask=selected_mask)
    tl.store(topk_probs + base_offset, moe_probs, mask=selected_mask)
    tl.store(topk_full_probs + base_offset, selected_full_probs, mask=selected_mask)
    tl.atomic_add(
        token_counts_i32 + selected_idx,
        1,
        sem="relaxed",
        mask=selected_mask,
    )


@triton.jit
def _topk_softmax_lbl_stats_backward_kernel(
    logits,
    topk_idx,
    topk_probs,
    grad_topk_probs,
    grad_prob_sum,
    grad_logits,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    HAS_TOPK: tl.constexpr,
    HAS_LBL: tl.constexpr,
):
    token = tl.program_id(0)
    offs = tl.arange(0, BLOCK_E)
    mask = offs < E
    grad = tl.zeros((BLOCK_E,), tl.float32)

    if HAS_LBL:
        vals = tl.load(
            logits + token * E + offs,
            mask=mask,
            other=-3.4028234663852886e38,
        ).to(tl.float32)
        full_m = tl.max(vals, axis=0)
        full_exp = tl.where(mask, tl.exp(vals - full_m), 0.0)
        full_probs = full_exp / tl.sum(full_exp, axis=0)
        full_grad = tl.load(grad_prob_sum + offs, mask=mask, other=0.0).to(tl.float32)
        full_dot = tl.sum(full_probs * full_grad, axis=0)
        grad += full_probs * (full_grad - full_dot)

    if HAS_TOPK:
        base_offset = token * TOP_K
        topk_dot = 0.0
        for slot in tl.static_range(0, TOP_K):
            prob = tl.load(topk_probs + base_offset + slot).to(tl.float32)
            prob_grad = tl.load(grad_topk_probs + base_offset + slot).to(tl.float32)
            topk_dot += prob * prob_grad
        for slot in tl.static_range(0, TOP_K):
            index = tl.load(topk_idx + base_offset + slot)
            prob = tl.load(topk_probs + base_offset + slot).to(tl.float32)
            prob_grad = tl.load(grad_topk_probs + base_offset + slot).to(tl.float32)
            contribution = prob * (prob_grad - topk_dot)
            grad += tl.where(offs == index, contribution, 0.0)

    tl.store(grad_logits + token * E + offs, grad, mask=mask)


class _TritonTopkSoftmaxLblStats(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: Tensor, top_k: int):
        if not logits.is_cuda or not logits.is_contiguous():
            raise ValueError("optimized router requires contiguous CUDA logits")
        num_tokens, num_experts = logits.shape
        if not 1 <= num_experts <= _MAX_EXPERTS:
            raise ValueError(f"optimized router requires at most {_MAX_EXPERTS} experts, " f"got {num_experts}")
        if not 1 <= top_k <= 32:
            raise ValueError(f"top_k must be in [1, 32], got {top_k}")

        topk_idx = torch.empty((num_tokens, top_k), device=logits.device, dtype=torch.int64)
        topk_probs = torch.empty((num_tokens, top_k), device=logits.device, dtype=torch.float32)
        topk_full_probs = torch.empty_like(topk_probs)
        prob_sum = torch.zeros((num_experts,), device=logits.device, dtype=torch.float32)
        token_counts_i32 = torch.zeros((num_experts,), device=logits.device, dtype=torch.int32)
        _topk_softmax_lbl_stats_kernel[(num_tokens,)](
            logits,
            topk_idx,
            topk_probs,
            topk_full_probs,
            prob_sum,
            token_counts_i32,
            E=num_experts,
            TOP_K=top_k,
            BLOCK_E=triton.next_power_of_2(num_experts),
            BLOCK_K=triton.next_power_of_2(top_k),
        )
        token_counts = token_counts_i32.to(torch.int64)
        ctx.save_for_backward(logits, topk_idx, topk_probs)
        ctx.logits_shape = tuple(logits.shape)
        ctx.top_k = top_k
        ctx.mark_non_differentiable(topk_idx, topk_full_probs, token_counts)
        ctx.set_materialize_grads(False)
        return topk_idx, topk_probs, topk_full_probs, prob_sum, token_counts

    @staticmethod
    def backward(
        ctx,
        _grad_topk_idx,
        grad_topk_probs,
        _grad_topk_full_probs,
        grad_prob_sum,
        _grad_token_counts,
    ):
        logits, topk_idx, topk_probs = ctx.saved_tensors
        if grad_topk_probs is None and grad_prob_sum is None:
            return None, None
        num_tokens, num_experts = ctx.logits_shape
        grad_logits = torch.empty_like(logits, dtype=torch.float32)
        dummy = logits
        _topk_softmax_lbl_stats_backward_kernel[(num_tokens,)](
            logits,
            topk_idx,
            topk_probs,
            grad_topk_probs if grad_topk_probs is not None else dummy,
            grad_prob_sum if grad_prob_sum is not None else dummy,
            grad_logits,
            E=num_experts,
            TOP_K=ctx.top_k,
            BLOCK_E=triton.next_power_of_2(num_experts),
            HAS_TOPK=grad_topk_probs is not None,
            HAS_LBL=grad_prob_sum is not None,
        )
        return grad_logits.to(logits.dtype), None


def topk_softmax_lbl_stats(logits: Tensor, top_k: int):
    """Compute softmax top-k routes and load-balancing statistics."""
    return _TritonTopkSoftmaxLblStats.apply(logits, top_k)


__all__ = ["topk_softmax_lbl_stats"]
