# Copyright (c) 2026, Wentao Guo, Mayank Mishra, Xinle Cheng, Ion Stoica, Tri Dao
# Modified by YANDEX LLC.
# ruff: noqa
# mypy: disable-error-code="misc,no-untyped-def"
# fmt: off

import math
import torch
import triton
import triton.language as tl
from ..enums import LIBRARY_NAME
from .bitmatrix import (
    _bitmatrix_metadata_compute_stage1,
    _bitmatrix_metadata_compute_stage2,
    _keyed_add,
)


@triton.jit
def _compute_col_partial_sum_kernel(
    topk_indices_ptr,
    partial_sum_ptr,
    T,
    E: tl.constexpr,
    n_tiles,
    TOKENS_PER_TILE: tl.constexpr,
    K_POW2: tl.constexpr,
    K: tl.constexpr,
    E_POW2: tl.constexpr,
):
    tile_id = tl.program_id(0)
    for e_start in tl.static_range(0, E, E_POW2):
        e_offs = e_start + tl.arange(0, E_POW2)
        tl.store(
            partial_sum_ptr + e_offs * n_tiles + tile_id,
            tl.zeros([E_POW2], tl.int32),
            mask=e_offs < E,
        )
    tok_offs = tile_id * TOKENS_PER_TILE + tl.arange(0, TOKENS_PER_TILE)
    k_offs = tl.arange(0, K_POW2)
    tok_mask = tok_offs < T
    load_mask = tok_mask[:, None] & (k_offs[None, :] < K)
    safe_k = tl.minimum(k_offs, K - 1)
    expert_ids = tl.load(
        topk_indices_ptr + tok_offs[:, None] * K + safe_k[None, :],
        mask=load_mask,
        other=-1,
    )
    flat_experts = tl.reshape(expert_ids, [TOKENS_PER_TILE * K_POW2])
    flat_mask = tl.reshape(load_mask, [TOKENS_PER_TILE * K_POW2])
    safe_experts = tl.where(flat_mask, flat_experts, 0)
    tl.atomic_add(
        partial_sum_ptr + safe_experts * n_tiles + tile_id,
        tl.full([TOKENS_PER_TILE * K_POW2], 1, dtype=tl.int32),
        mask=flat_mask,
    )


@torch.library.custom_op(
    f"{LIBRARY_NAME}::TC_topk_router_metadata",
    mutates_args={
        "expert_frequency",
        "expert_frequency_offset",
        "x_gather_idx",
        "padded_gather_idx",
        "padded_grouped_idx",
        "s_scatter_idx",
        "s_reverse_scatter_idx",
    },
)
def TC_topk_router_metadata_triton(
    topk_router_indices: torch.Tensor,
    E: int,
    expert_frequency: torch.Tensor,
    expert_frequency_offset: torch.Tensor,
    x_gather_idx: torch.Tensor,
    s_scatter_idx: torch.Tensor,
    s_reverse_scatter_idx: torch.Tensor,
    padded_gather_idx: torch.Tensor | None,
    padded_grouped_idx: torch.Tensor | None,
) -> None:
    T, K = topk_router_indices.size()
    TK = T * K
    device = topk_router_indices.device
    E_POW2 = triton.next_power_of_2(E)
    K_POW2 = triton.next_power_of_2(K)
    TOKENS_PER_BLOCK = 1024 // K_POW2
    n_tiles = triton.cdiv(T, TOKENS_PER_BLOCK)
    col_partial_sum_trans = torch.empty(E, n_tiles, dtype=torch.int32, device=device)
    _compute_col_partial_sum_kernel[n_tiles,](
        topk_router_indices,
        col_partial_sum_trans,
        T,
        E,
        n_tiles,
        TOKENS_PER_TILE=TOKENS_PER_BLOCK,
        K_POW2=K_POW2,
        K=K,
        E_POW2=E_POW2,
    )
    expert_frequency.copy_(col_partial_sum_trans.sum(dim=1, dtype=torch.int32))
    col_partial_sum = col_partial_sum_trans.T
    _bitmatrix_metadata_compute_stage1[E + 2,](
        expert_frequency,
        expert_frequency_offset,
        E,
        col_partial_sum,
        n_tiles,
        TK,
        BLOCK_M=128,
        BLOCK_N=E_POW2,
    )
    has_padded = padded_gather_idx is not None
    _bitmatrix_metadata_compute_stage2[n_tiles,](
        s_scatter_idx,
        s_reverse_scatter_idx,
        x_gather_idx,
        padded_gather_idx if has_padded else x_gather_idx,
        padded_grouped_idx if has_padded else x_gather_idx,
        topk_router_indices,
        T,
        col_partial_sum,
        n_tiles,
        expert_frequency_offset[:E],
        K_POW2=K_POW2,
        TOKENS_PER_BLOCK=TOKENS_PER_BLOCK,
        K=K,
        HAS_PADDED=has_padded,
    )


@triton.jit
def _general_compute_col_partial_sum_kernel(
    selected_E_ptr,
    partial_sum_ptr,
    TK,
    E: tl.constexpr,
    n_tiles,
    BLOCK_SIZE: tl.constexpr,
    E_POW2: tl.constexpr,
):
    tile_id = tl.program_id(0)
    for e_start in tl.static_range(0, E, E_POW2):
        e_offs = e_start + tl.arange(0, E_POW2)
        tl.store(
            partial_sum_ptr + e_offs * n_tiles + tile_id,
            tl.zeros([E_POW2], tl.int32),
            mask=e_offs < E,
        )
    offs = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < TK
    expert_ids = tl.load(selected_E_ptr + offs, mask=mask, other=-1)
    safe_experts = tl.where(mask, expert_ids, 0)
    tl.atomic_add(
        partial_sum_ptr + safe_experts * n_tiles + tile_id,
        tl.full([BLOCK_SIZE], 1, dtype=tl.int32),
        mask=mask,
    )


@triton.jit
def _general_metadata_compute_stage2(
    s_scatter_idx_ptr,
    s_reverse_scatter_idx_ptr,
    x_gather_idx_ptr,
    padded_gather_idx_ptr,
    padded_grouped_idx_ptr,
    selected_E_ptr,
    sorted_selected_T_ptr,
    TK,
    partial_sum_ptr,
    n_tiles,
    expert_offs_ptr,
    BLOCK_SIZE: tl.constexpr,
    HAS_PADDED: tl.constexpr,
):
    tl.static_assert(BLOCK_SIZE <= 32768)
    pid_m = tl.program_id(0)
    offs_local = tl.arange(0, BLOCK_SIZE)
    offs_global = pid_m * BLOCK_SIZE + offs_local
    mask = offs_global < TK
    expert = tl.load(selected_E_ptr + offs_global, mask=mask, other=-1).to(tl.uint32)
    kv_pairs = tl.sort((expert << 16 | offs_local).to(tl.uint32), 0)
    expert = kv_pairs >> 16
    mask = expert != 65535
    scan_input = kv_pairs & 4294901760 | 1
    inclusive_run_lengths = tl.associative_scan(scan_input, 0, _keyed_add)
    within_expert_rank = inclusive_run_lengths - 1 & 65535
    expert_off = tl.load(expert_offs_ptr + expert, mask=mask)
    s_reverse_scatter_val = tl.load(partial_sum_ptr + pid_m + expert * n_tiles, mask=mask)
    s_reverse_scatter_val += expert_off
    s_reverse_scatter_val += within_expert_rank
    presort_offs = kv_pairs & 65535
    entry_idx = pid_m * BLOCK_SIZE + presort_offs
    token_idx = tl.load(sorted_selected_T_ptr + entry_idx, mask=mask)
    tl.store(s_reverse_scatter_idx_ptr + entry_idx, s_reverse_scatter_val, mask=mask)
    tl.store(s_scatter_idx_ptr + s_reverse_scatter_val, entry_idx, mask=mask)
    tl.store(x_gather_idx_ptr + s_reverse_scatter_val, token_idx, mask=mask)
    if HAS_PADDED:
        padded_row = (expert_off // 128 + expert.to(tl.int32)) * 128 + (s_reverse_scatter_val - expert_off)
        tl.store(padded_gather_idx_ptr + padded_row, token_idx, mask=mask)
        tl.store(padded_grouped_idx_ptr + padded_row, s_reverse_scatter_val, mask=mask)


@triton.jit
def _token_offset_searchsorted_kernel(sorted_T_ptr, offset_ptr, T, TK, BLOCK_SIZE: tl.constexpr, N_ITERS: tl.constexpr):
    pid = tl.program_id(0)
    t_offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = t_offs <= T
    t_vals = t_offs.to(tl.int32)
    lo = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    hi = tl.full([BLOCK_SIZE], TK, dtype=tl.int32)
    for _ in tl.static_range(0, N_ITERS):
        mid = lo + hi >> 1
        safe_mid = tl.where(mid < TK, mid, 0)
        val = tl.load(sorted_T_ptr + safe_mid, mask=mask & (TK > 0), other=T)
        go_right = (val < t_vals) & (mid < TK)
        lo = tl.where(go_right, mid + 1, lo)
        hi = tl.where(go_right, hi, mid)
    tl.store(offset_ptr + t_offs, lo, mask=mask)


@torch.library.custom_op(
    f"{LIBRARY_NAME}::general_routing_router_metadata",
    mutates_args={
        "expert_frequency",
        "expert_frequency_offset",
        "x_gather_idx",
        "s_scatter_idx",
        "s_reverse_scatter_idx",
        "num_activated_expert_per_token_offset",
        "padded_gather_idx",
        "padded_grouped_idx",
    },
)
def _general_routing_router_metadata_triton(
    sorted_selected_T: torch.Tensor,
    selected_E: torch.Tensor,
    T: int,
    E: int,
    expert_frequency: torch.Tensor,
    expert_frequency_offset: torch.Tensor,
    x_gather_idx: torch.Tensor,
    s_scatter_idx: torch.Tensor,
    s_reverse_scatter_idx: torch.Tensor,
    num_activated_expert_per_token_offset: torch.Tensor,
    padded_gather_idx: torch.Tensor | None,
    padded_grouped_idx: torch.Tensor | None,
) -> None:
    TK = selected_E.size(0)
    device = selected_E.device
    E_POW2 = triton.next_power_of_2(E)
    BLOCK_SIZE = 1024
    n_tiles = triton.cdiv(TK, BLOCK_SIZE)
    col_partial_sum_trans = torch.empty(E, n_tiles, dtype=torch.int32, device=device)
    _general_compute_col_partial_sum_kernel[n_tiles,](
        selected_E,
        col_partial_sum_trans,
        TK,
        E,
        n_tiles,
        BLOCK_SIZE=BLOCK_SIZE,
        E_POW2=E_POW2,
    )
    expert_frequency.copy_(col_partial_sum_trans.sum(dim=1, dtype=torch.int32))
    col_partial_sum = col_partial_sum_trans.T
    _bitmatrix_metadata_compute_stage1[E + 2,](
        expert_frequency,
        expert_frequency_offset,
        E,
        col_partial_sum,
        n_tiles,
        TK,
        BLOCK_M=128,
        BLOCK_N=E_POW2,
    )
    has_padded = padded_gather_idx is not None
    assert has_padded == (padded_grouped_idx is not None)
    _general_metadata_compute_stage2[n_tiles,](
        s_scatter_idx,
        s_reverse_scatter_idx,
        x_gather_idx,
        padded_gather_idx if has_padded else x_gather_idx,
        padded_grouped_idx if has_padded else x_gather_idx,
        selected_E,
        sorted_selected_T,
        TK,
        col_partial_sum,
        n_tiles,
        expert_frequency_offset[:E],
        BLOCK_SIZE=BLOCK_SIZE,
        HAS_PADDED=has_padded,
    )
    N_ITERS = max(1, math.ceil(math.log2(TK + 1)))
    TOKEN_BLOCK = 1024
    n_token_blocks = triton.cdiv(T + 1, TOKEN_BLOCK)
    _token_offset_searchsorted_kernel[n_token_blocks,](
        sorted_selected_T,
        num_activated_expert_per_token_offset,
        T,
        TK,
        BLOCK_SIZE=TOKEN_BLOCK,
        N_ITERS=N_ITERS,
    )


def general_routing_router_metadata_triton(
    sorted_selected_T: torch.Tensor,
    selected_E: torch.Tensor,
    T: int,
    E: int,
    expert_frequency: torch.Tensor,
    expert_frequency_offset: torch.Tensor,
    x_gather_idx: torch.Tensor,
    s_scatter_idx: torch.Tensor,
    s_reverse_scatter_idx: torch.Tensor,
    num_activated_expert_per_token_offset: torch.Tensor,
    padded_gather_idx: torch.Tensor | None = None,
    padded_grouped_idx: torch.Tensor | None = None,
) -> None:
    """Build general-routing metadata, optionally including FP8 padded SFA maps."""
    _general_routing_router_metadata_triton(
        sorted_selected_T,
        selected_E,
        T,
        E,
        expert_frequency,
        expert_frequency_offset,
        x_gather_idx,
        s_scatter_idx,
        s_reverse_scatter_idx,
        num_activated_expert_per_token_offset,
        padded_gather_idx,
        padded_grouped_idx,
    )


@triton.jit
def _gather_padded_sfa_kernel(
    x_sc_ptr,
    idx_ptr,
    out_ptr,
    T,
    total_padded_M,
    SF_K: tl.constexpr,
    SF_K_POW2: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < total_padded_M
    token = tl.load(idx_ptr + rows, mask=row_mask, other=T)
    valid = row_mask & (token >= 0) & (token < T)
    k = tl.arange(0, SF_K_POW2)
    k_mask = k < SF_K
    src = tl.load(
        x_sc_ptr + token[:, None] + k[None, :] * T,
        mask=valid[:, None] & k_mask[None, :],
        other=0.0,
    )
    tl.store(
        out_ptr + rows[:, None] + k[None, :] * total_padded_M,
        src,
        mask=row_mask[:, None] & k_mask[None, :],
    )


def gather_padded_sfa(x_sc: torch.Tensor, idx: torch.Tensor, total_padded_M: int) -> torch.Tensor:
    """Build a dQaccum-padded SFA in one kernel: gather source block scales into
    expert-grouped padded rows via `idx` (padded row -> source row). Real rows come from
    the metadata kernel; padding rows (never written, hence garbage in `idx`) are bounds-
    filtered and land as don't-care values the GEMM discards. Used for both projections:
    up-proj passes token-order x_sc + padded_gather_idx, down-proj grouped a_sc + padded_grouped_idx.

    Returns (total_padded_M, SF_K) stored M-contiguous (strides (1, total_padded_M)),
    the SM90 SFA TMA's preferred layout.
    """
    T, SF_K = x_sc.shape
    out = torch.empty(SF_K, total_padded_M, dtype=torch.float32, device=x_sc.device).mT
    BLOCK_M = 128
    _gather_padded_sfa_kernel[triton.cdiv(total_padded_M, BLOCK_M),](
        x_sc,
        idx,
        out,
        T,
        total_padded_M,
        SF_K=SF_K,
        SF_K_POW2=triton.next_power_of_2(SF_K),
        BLOCK_M=BLOCK_M,
    )
    return out
