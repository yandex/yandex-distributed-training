# ruff: noqa: I001, TID252
# mypy: disable-error-code="no-untyped-call"
# fmt: off

"""Tensor-only local Sonic MXFP8 routing and expert execution."""

import torch

from ..kernels.quant import dqaccum_total_padded_m
from ..kernels.router_stats import sonic_router_stats
from ..kernels.triton_kernels import TC_topk_router_metadata_triton

from .backward import TC_Softmax_Topk_Router_Function
from .backward_fp8 import _DownProjectionFP8, _UpProjectionFP8
from .enums import ActivationType
from .fp8_tensor import FP8BlockwiseTensor


def forward(
    x: torch.Tensor,
    router_logits: torch.Tensor,
    up_gate_proj: FP8BlockwiseTensor,
    down_proj: FP8BlockwiseTensor,
    top_k: int,
    padding_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_experts = router_logits.shape[-1]
    top_k_scores, top_k_indices = TC_Softmax_Topk_Router_Function.apply(router_logits, num_experts, top_k, True, False)
    prob_sum, counts = sonic_router_stats(router_logits, top_k_indices, padding_mask)

    num_tokens = x.shape[0]
    num_routes = num_tokens * top_k
    scatter_idx = torch.empty(num_routes, dtype=torch.int32, device=x.device)
    reverse_scatter_idx = torch.empty_like(scatter_idx)
    x_gather_idx = torch.empty_like(scatter_idx)
    # Metadata includes padded tokens; only the auxiliary statistics exclude them.
    expert_frequency = torch.empty_like(counts)
    cu_seqlens = torch.empty(num_experts + 1, dtype=torch.int32, device=x.device)
    total_padded_m = dqaccum_total_padded_m(num_routes, num_experts)
    padded_gather_idx = torch.empty(total_padded_m, dtype=torch.int32, device=x.device)
    padded_grouped_idx = torch.empty_like(padded_gather_idx)
    TC_topk_router_metadata_triton(
        top_k_indices,
        num_experts,
        expert_frequency,
        cu_seqlens,
        x_gather_idx,
        scatter_idx,
        reverse_scatter_idx,
        padded_gather_idx,
        padded_grouped_idx,
    )
    postact, preact = _UpProjectionFP8.apply(
        x,
        up_gate_proj,
        cu_seqlens,
        x_gather_idx,
        reverse_scatter_idx,
        padded_gather_idx,
        padded_grouped_idx,
        total_padded_m,
        num_tokens,
        num_routes,
        top_k,
        None,
        ActivationType.SWIGLU,
        not torch.is_grad_enabled(),
        None,
    )
    out = _DownProjectionFP8.apply(
        postact,
        preact,
        down_proj,
        top_k_scores,
        cu_seqlens,
        x_gather_idx,
        scatter_idx,
        reverse_scatter_idx,
        padded_gather_idx,
        padded_grouped_idx,
        total_padded_m,
        num_tokens,
        top_k,
        None,
        ActivationType.SWIGLU,
    )
    return out, prob_sum, counts
