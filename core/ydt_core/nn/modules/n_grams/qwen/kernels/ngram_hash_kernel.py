# ruff: noqa: N803, N806, PLR2004
# mypy: disable-error-code="no-untyped-def,misc"

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["num_seqs", "S"])
def _compute_hashes_kernel(
    input_ids,  # [S]
    sequence_offsets,  # [num_seqs + 1]
    heads_vocab_sizes,  # [E, n_grams - 1, k_hashes], contiguous
    heads_offsets,  # [E, n_grams - 1, k_hashes], contiguous
    layer_multipliers,  # [E, n_grams], contiguous
    history,  # [E, num_seqs, n_grams - 1], contiguous; read-only here
    output,  # [E, S, total_hashes], contiguous
    num_seqs,
    S,
    n_grams: tl.constexpr,
    k_hashes: tl.constexpr,
    eos_token_id: tl.constexpr,
    SINGLE_SEQUENCE: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Compute all N-gram orders, omitting sequence lookup for a single sequence."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_e = tl.program_id(1).to(tl.int64)
    pid_k = tl.program_id(2).to(tl.int64)

    save_last: tl.constexpr = n_grams - 1
    total_hashes: tl.constexpr = save_last * k_hashes

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < S

    if SINGLE_SEQUENCE:
        seq_start = 0
        history_offset = pid_e * save_last
    else:
        # Find the document boundary so N-grams cannot cross packed sequences.
        # Keep num_seqs runtime, including batches with empty sequences.
        seq_lo = tl.zeros((BLOCK_M,), dtype=tl.int64)
        seq_hi = tl.full((BLOCK_M,), num_seqs, dtype=tl.int64)
        for _ in tl.range(0, SEARCH_STEPS):
            mid = (seq_lo + seq_hi) // 2
            mid_next = tl.load(
                sequence_offsets + mid + 1,
                mask=mid < num_seqs,
                other=S,
            )
            go_right = offs_m >= mid_next
            seq_lo = tl.where(go_right, mid + 1, seq_lo)
            seq_hi = tl.where(go_right, seq_hi, mid)

        seq_id = seq_lo
        seq_start = tl.load(
            sequence_offsets + seq_id,
            mask=mask_m & (seq_id < num_seqs),
            other=0,
        )
        history_offset = (pid_e * num_seqs + seq_id) * save_last

    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_k = offs_k < k_hashes

    # XOR prefixes share token loads and products across all N-gram orders.
    mixed_ids = tl.zeros((BLOCK_M,), dtype=tl.int64)
    crossed_eos = tl.full((BLOCK_M,), False, dtype=tl.int1)
    for position in tl.static_range(0, n_grams):
        abs_pos = offs_m - position
        from_input = abs_pos >= seq_start

        input_tok = tl.load(
            input_ids + abs_pos,
            mask=mask_m & from_input,
            other=eos_token_id,
        ).to(tl.int64)

        hist_idx = abs_pos - seq_start + save_last
        hist_ptr = history + history_offset + hist_idx
        hist_tok = tl.load(
            hist_ptr,
            mask=mask_m & (~from_input) & (hist_idx >= 0) & (hist_idx < save_last),
            other=eos_token_id,
        ).to(tl.int64)

        multiplier = tl.load(layer_multipliers + pid_e * n_grams + position).to(
            tl.int64
        )
        tok = tl.where(from_input, input_tok, hist_tok)
        if position > 0:
            crossed_eos |= tok == eos_token_id
            tok = tl.where(crossed_eos, eos_token_id, tok)
        mixed_ids ^= tok * multiplier

        if position > 0:
            offs_h = (position - 1) * k_hashes + offs_k
            moduli = tl.load(
                heads_vocab_sizes + pid_e * total_hashes + offs_h,
                mask=mask_k,
                other=1,
            ).to(tl.int64)
            offsets = tl.load(
                heads_offsets + pid_e * total_hashes + offs_h,
                mask=mask_k,
                other=0,
            ).to(tl.int64)
            hashes = tl.expand_dims(mixed_ids, 1) % tl.expand_dims(moduli, 0)
            values = hashes + tl.expand_dims(offsets, 0)
            out_ptrs = (
                output
                + pid_e * S * total_hashes
                + tl.expand_dims(offs_m, 1) * total_hashes
                + tl.expand_dims(offs_h, 0)
            )
            tl.store(
                out_ptrs,
                values,
                mask=tl.expand_dims(mask_m, 1) & tl.expand_dims(mask_k, 0),
            )


@triton.jit(do_not_specialize=["S"])
def _update_history_single_sequence_kernel(
    input_ids,  # [S]
    history,  # [E, 1, save_last], updated in-place
    S,
    save_last: tl.constexpr,
    BLOCK_HISTORY: tl.constexpr,
):
    pid_e = tl.program_id(0).to(tl.int64)
    idx = tl.arange(0, BLOCK_HISTORY).to(tl.int64)
    mask = idx < save_last

    # Tail of [old_history | input_ids]. All old values are loaded before the
    # store, avoiding aliasing problems for short decode steps.
    combined_pos = S + idx
    from_old = combined_pos < save_last

    old_val = tl.load(
        history + pid_e * save_last + combined_pos,
        mask=mask & from_old,
        other=0,
    )

    input_rel = combined_pos - save_last
    new_val = tl.load(
        input_ids + input_rel,
        mask=mask & (~from_old) & (input_rel >= 0) & (input_rel < S),
        other=0,
    )

    tok = tl.where(from_old, old_val, new_val)
    # Finish history reads across all warps before overwriting the same buffer.
    tl.debug_barrier()
    tl.store(history + pid_e * save_last + idx, tok, mask=mask)


@triton.jit(do_not_specialize=["num_seqs"])
def _update_history_packed_kernel(
    input_ids,  # [S]
    sequence_offsets,  # [num_seqs + 1]
    history,  # [E, num_seqs, save_last], updated in-place
    num_seqs,
    save_last: tl.constexpr,
    BLOCK_HISTORY: tl.constexpr,
):
    pid_e = tl.program_id(0).to(tl.int64)
    seq_id = tl.program_id(1).to(tl.int64)

    seq_start = tl.load(sequence_offsets + seq_id).to(tl.int64)
    seq_end = tl.load(sequence_offsets + seq_id + 1).to(tl.int64)
    seq_len = seq_end - seq_start

    if seq_len > 0:
        idx = tl.arange(0, BLOCK_HISTORY).to(tl.int64)
        mask = idx < save_last
        combined_pos = seq_len + idx
        from_old = combined_pos < save_last

        old_ptr = (
            history + pid_e * num_seqs * save_last + seq_id * save_last + combined_pos
        )
        old_val = tl.load(old_ptr, mask=mask & from_old, other=0)

        input_rel = combined_pos - save_last
        new_val = tl.load(
            input_ids + seq_start + input_rel,
            mask=mask & (~from_old) & (input_rel >= 0) & (input_rel < seq_len),
            other=0,
        )

        tok = tl.where(from_old, old_val, new_val)
        dst_ptr = history + pid_e * num_seqs * save_last + seq_id * save_last + idx
        # seq_len is uniform across the block, so every warp reaches the barrier.
        tl.debug_barrier()
        tl.store(dst_ptr, tok, mask=mask)


def compute_hashes_triton(
    input_ids: torch.Tensor,  # [S]
    sequence_offsets: torch.Tensor,  # [num_seqs + 1]
    heads_vocab_sizes: torch.Tensor,  # [E, n_grams - 1, k_hashes]
    heads_offsets: torch.Tensor,  # [E, n_grams - 1, k_hashes]
    layer_multipliers: torch.Tensor,  # [E, n_grams]
    *,
    history: torch.Tensor,  # [E, num_seqs, n_grams - 1]
    n_grams: int,
    k_hashes: int,
    eos_token_id: int = 0,
    block_m: int = 64,
    block_h: int = 32,
) -> torch.Tensor:
    """Compute N-gram hashes from prepared history without modifying it.

    Older context is replaced by EOS when looking past a preceding EOS token.
    A compile-time single-sequence path skips packed sequence boundary lookup.
    """
    assert input_ids.is_cuda and sequence_offsets.is_cuda
    assert heads_vocab_sizes.is_cuda and heads_offsets.is_cuda
    assert layer_multipliers.is_cuda
    assert input_ids.dim() == 1 and sequence_offsets.dim() == 1
    assert heads_vocab_sizes.dim() == 3 and heads_offsets.dim() == 3
    assert n_grams > 1 and k_hashes > 0
    assert block_m > 0 and block_h > 0

    S = input_ids.shape[0]
    num_seqs = sequence_offsets.shape[0] - 1
    E = heads_vocab_sizes.shape[0]
    save_last = n_grams - 1
    total_hashes = save_last * k_hashes

    if S > 0 and num_seqs == 0:
        raise ValueError("A non-empty input requires at least one sequence.")

    assert heads_vocab_sizes.shape == (E, save_last, k_hashes)
    assert heads_offsets.shape == heads_vocab_sizes.shape
    assert layer_multipliers.shape == (E, n_grams)

    input_ids = input_ids.contiguous()
    sequence_offsets = sequence_offsets.contiguous()
    heads_vocab_sizes = heads_vocab_sizes.contiguous()
    heads_offsets = heads_offsets.contiguous()
    layer_multipliers = layer_multipliers.contiguous()

    assert history.is_cuda and history.shape == (E, num_seqs, save_last)
    history = history.contiguous()

    output = torch.empty(E, S, total_hashes, device=input_ids.device, dtype=torch.long)
    if S == 0:
        return output

    # tl.arange requires a power-of-two tile size. The K tile is bounded to
    # avoid excessive register pressure; usually all k_hashes fit in one tile.
    block_m = triton.next_power_of_2(block_m)
    block_k = triton.next_power_of_2(max(1, min(k_hashes, block_h, 32)))
    num_k_blocks = triton.cdiv(k_hashes, block_k)

    grid_hash = (
        triton.cdiv(S, block_m),
        E,
        num_k_blocks,
    )

    _compute_hashes_kernel[grid_hash](
        input_ids,
        sequence_offsets,
        heads_vocab_sizes,
        heads_offsets,
        layer_multipliers,
        history=history,
        output=output,
        num_seqs=num_seqs,
        S=S,
        n_grams=n_grams,
        k_hashes=k_hashes,
        eos_token_id=eos_token_id,
        SINGLE_SEQUENCE=num_seqs == 1,
        SEARCH_STEPS=32,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
    )

    return output


def update_history_triton(
    input_ids: torch.Tensor,  # [S]
    sequence_offsets: torch.Tensor,  # [num_seqs + 1]
    history: torch.Tensor,  # [E, num_seqs, n_grams - 1]
) -> torch.Tensor:
    """Update the contiguous history buffer and return it for the cache owner."""
    assert input_ids.is_cuda and sequence_offsets.is_cuda and history.is_cuda
    assert input_ids.dim() == 1 and sequence_offsets.dim() == 1
    assert history.dim() == 3

    S = input_ids.shape[0]
    num_seqs = sequence_offsets.shape[0] - 1
    E, history_seqs, save_last = history.shape
    assert history_seqs == num_seqs and save_last > 0
    if S > 0 and num_seqs == 0:
        raise ValueError("A non-empty input requires at least one sequence.")
    if S == 0:
        return history

    input_ids = input_ids.contiguous()
    sequence_offsets = sequence_offsets.contiguous()
    history = history.contiguous()
    if num_seqs == 1:
        _update_history_single_sequence_kernel[(E,)](
            input_ids,
            history,
            S,
            save_last,
            BLOCK_HISTORY=triton.next_power_of_2(save_last),
        )
    else:
        _update_history_packed_kernel[(E, num_seqs)](
            input_ids,
            sequence_offsets,
            history,
            num_seqs,
            save_last,
            BLOCK_HISTORY=triton.next_power_of_2(save_last),
        )
    return history
