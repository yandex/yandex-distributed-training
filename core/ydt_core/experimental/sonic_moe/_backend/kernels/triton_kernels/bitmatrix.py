# ruff: noqa: N803, N806, PLR2004
# mypy: disable-error-code="misc,no-untyped-def"
# fmt: off

import triton
import triton.language as tl


@triton.jit
def _keyed_add(x, y):
    key_mask: tl.constexpr = 4294901760
    kx = x & key_mask
    ky = y & key_mask
    z = tl.where(kx == ky, x + y - kx, y)
    return z


@triton.jit
def _bitmatrix_metadata_compute_stage1(
    expert_freq_ptr,
    expert_freq_offs_ptr,
    E: tl.constexpr,
    partial_sum_ptr,
    n_tiles,
    TK,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < E:
        expert_partial_sum_ptr = partial_sum_ptr + pid * n_tiles
        curr_sum = 0
        for start in range(0, n_tiles, BLOCK_M):
            offs = start + tl.arange(0, BLOCK_M)
            tile_counts = tl.load(expert_partial_sum_ptr + offs, mask=offs < n_tiles, other=0)
            excl_cumsum = tl.cumsum(tile_counts, 0) - tile_counts + curr_sum
            curr_sum += tl.sum(tile_counts, 0)
            tl.store(expert_partial_sum_ptr + offs, excl_cumsum, mask=offs < n_tiles)
    elif pid == E:
        curr_sum = 0
        for start in tl.static_range(0, E, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            expert_freq = tl.load(expert_freq_ptr + offs, mask=offs < E, other=0)
            excl_cumsum = tl.cumsum(expert_freq, 0) - expert_freq + curr_sum
            curr_sum += tl.sum(expert_freq, 0)
            tl.store(expert_freq_offs_ptr + offs, excl_cumsum, mask=offs < E)
    elif pid == E + 1:
        tl.store(expert_freq_offs_ptr + E, TK)


@triton.jit
def _bitmatrix_metadata_compute_stage2(
    s_scatter_idx_ptr,
    s_reverse_scatter_idx_ptr,
    x_gather_idx_ptr,
    padded_gather_idx_ptr,
    padded_grouped_idx_ptr,
    topk_indices_ptr,
    T,
    partial_sum_ptr,
    n_tiles,
    expert_offs_ptr,
    K_POW2: tl.constexpr,
    K: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    HAS_PADDED: tl.constexpr,
):
    BLOCK_SIZE: tl.constexpr = TOKENS_PER_BLOCK * K_POW2
    IS_POW2_K: tl.constexpr = K == K_POW2
    tl.static_assert(BLOCK_SIZE <= 32768)
    pid_m = tl.program_id(0)
    offs_local = tl.arange(0, BLOCK_SIZE)
    offs_global = pid_m * BLOCK_SIZE + offs_local
    mask = offs_global < T * K_POW2
    if IS_POW2_K:
        expert = tl.load(topk_indices_ptr + offs_global, mask=mask, other=-1).to(tl.uint32)
    else:
        token_i_local = offs_local // K_POW2
        k_slot = offs_local % K_POW2
        token_i_global = pid_m * TOKENS_PER_BLOCK + token_i_local
        load_mask = mask & (k_slot < K)
        safe_k = tl.minimum(k_slot, K - 1)
        expert = tl.load(topk_indices_ptr + token_i_global * K + safe_k, mask=load_mask, other=-1).to(tl.uint32)
    kv_pairs = tl.sort((expert << 16 | offs_local).to(tl.uint32), 0)
    expert = kv_pairs >> 16
    mask = expert != 65535
    scan_input = kv_pairs & 4294901760 | 1
    inclusive_run_lengths = tl.associative_scan(scan_input, 0, _keyed_add)
    within_expert_rank = inclusive_run_lengths - 1 & 65535
    expert_off = tl.load(expert_offs_ptr + expert, mask=mask)
    s_reverse_scatter_idx = tl.load(partial_sum_ptr + pid_m + expert * n_tiles, mask=mask)
    s_reverse_scatter_idx += expert_off
    s_reverse_scatter_idx += within_expert_rank
    if HAS_PADDED:
        padded_row = (expert_off // 128 + expert.to(tl.int32)) * 128 + (s_reverse_scatter_idx - expert_off)
    if IS_POW2_K:
        presort_offs = kv_pairs & 65535
        entry_idx = pid_m * BLOCK_SIZE + presort_offs
        token = entry_idx // K_POW2
        tl.store(s_reverse_scatter_idx_ptr + entry_idx, s_reverse_scatter_idx, mask=mask)
        tl.store(s_scatter_idx_ptr + s_reverse_scatter_idx, entry_idx, mask=mask)
        tl.store(x_gather_idx_ptr + s_reverse_scatter_idx, token, mask=mask)
        if HAS_PADDED:
            tl.store(padded_gather_idx_ptr + padded_row, token, mask=mask)
            tl.store(padded_grouped_idx_ptr + padded_row, s_reverse_scatter_idx, mask=mask)
    else:
        presort_offs = kv_pairs & 65535
        token_i_global_s = pid_m * TOKENS_PER_BLOCK + presort_offs // K_POW2
        entry_idx = token_i_global_s * K + presort_offs % K_POW2
        tl.store(s_reverse_scatter_idx_ptr + entry_idx, s_reverse_scatter_idx, mask=mask)
        tl.store(s_scatter_idx_ptr + s_reverse_scatter_idx, entry_idx, mask=mask)
        tl.store(x_gather_idx_ptr + s_reverse_scatter_idx, token_i_global_s, mask=mask)
        if HAS_PADDED:
            tl.store(padded_gather_idx_ptr + padded_row, token_i_global_s, mask=mask)
            tl.store(padded_grouped_idx_ptr + padded_row, s_reverse_scatter_idx, mask=mask)
