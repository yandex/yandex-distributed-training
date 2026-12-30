"""Shared n-gram table metadata and inference token history."""

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


def is_prime_miller_rabin(n: int) -> bool:
    """Deterministic Miller-Rabin primality test.

    For numbers < 3,825,123,056,546,413,051, testing with bases
    [2, 3, 5, 7, 11, 13, 17, 19, 23] is sufficient for deterministic results.
    """
    if n == 1:
        return False
    if n in [2, 3]:
        return True
    if n % 2 == 0:
        return False

    d = n - 1
    r = 0
    while d % 2 == 0:
        d //= 2
        r += 1

    bases = [2, 3, 5, 7, 11, 13, 17, 19, 23]

    for a in bases:
        if a >= n:
            break

        x = pow(a, d, n)

        if x == 1 or x == n - 1:
            continue

        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False

    return True


def find_nth_prime_after(start: int, count: int) -> int:
    """Find the ``count``-th prime number after ``start``."""
    prime = start
    for _ in range(count):
        prime += 1
        while not is_prime_miller_rabin(prime):
            prime += 1
    return prime


def get_ngram_vocab_sizes(
    n: int,
    k: int,
    ngram_vocab_size_base: int,
    ple_layer_index: int = 0,
) -> list[int]:
    total_hashes = (n - 1) * k
    first_global_head_idx = ple_layer_index * total_hashes
    return [
        find_nth_prime_after(
            ngram_vocab_size_base - 1,
            first_global_head_idx + head_idx + 1,
        )
        for head_idx in range(total_hashes)
    ]


class NGramHashBase(nn.Module, ABC):
    """Shared table metadata and history; subclasses initialize their hash buffers."""

    heads_vocab_sizes: torch.Tensor
    heads_offsets: torch.Tensor
    layer_multipliers: torch.Tensor
    history_tokens: torch.Tensor | None

    def __init__(
        self,
        vocab_size: int,
        n_grams: int,
        k_hashes: int,
        *,
        history_padding_id: int,
        make_ngram_vocab_size_divisible_by: int = 128,
        ngram_vocab_size_base: int = 2_000_000,
        ple_layer_index: int = 0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_grams = n_grams
        self.k_hashes = k_hashes
        self.make_ngram_vocab_size_divisible_by = make_ngram_vocab_size_divisible_by
        self.history_padding_id = history_padding_id
        self.ngram_vocab_size_base = ngram_vocab_size_base
        self.ple_layer_index = ple_layer_index
        self.total_hashes = (n_grams - 1) * k_hashes

        self.register_buffer(
            "heads_vocab_sizes",
            torch.empty(n_grams - 1, k_hashes, dtype=torch.long),
        )
        self.register_buffer(
            "heads_offsets",
            torch.empty(n_grams - 1, k_hashes, dtype=torch.long),
        )
        self.register_buffer(
            "layer_multipliers",
            torch.empty(n_grams, dtype=torch.long),
        )
        self.register_buffer("history_tokens", None, persistent=False)

    def reset_parameters(self) -> None:
        self.history_tokens = None
        device = self.heads_vocab_sizes.device
        vocab_size_values = get_ngram_vocab_sizes(
            n=self.n_grams,
            k=self.k_hashes,
            ngram_vocab_size_base=self.ngram_vocab_size_base,
            ple_layer_index=self.ple_layer_index,
        )
        heads_vocab_sizes = torch.tensor(
            vocab_size_values,
            dtype=torch.long,
            device=device,
        )
        self.vocab_total_size = sum(vocab_size_values)
        alignment = self.make_ngram_vocab_size_divisible_by
        self.padded_vocab_size = (
            (self.vocab_total_size + alignment - 1) // alignment * alignment
        )
        vocab_for_cumsum = torch.cat(
            [
                torch.zeros(1, dtype=torch.long, device=device),
                heads_vocab_sizes[:-1],
            ],
            dim=0,
        )
        heads_offsets = torch.cumsum(vocab_for_cumsum, dim=0)
        self.heads_vocab_sizes.copy_(heads_vocab_sizes.view_as(self.heads_vocab_sizes))
        self.heads_offsets.copy_(heads_offsets.view_as(self.heads_offsets))

    def prepare_history(
        self,
        input_ids: torch.Tensor,  # [S]
        sequence_offsets: torch.Tensor,  # [num_sequences + 1]
        is_prefill: bool = True,
        *,
        context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Select explicit context, fresh prefill padding, or cached decode history.

        IDs must already be in the family's hash vocabulary. Explicit context
        leaves the cache untouched; prefill resets it even without a tail update.
        """
        if context is not None:
            return context
        if is_prefill:
            self.history_tokens = torch.full(
                (sequence_offsets.shape[0] - 1, self.n_grams - 1),
                self.history_padding_id,
                dtype=torch.long,
                device=input_ids.device,
            )
        assert self.history_tokens is not None
        return self.history_tokens

    def _prepare_hash_inputs(
        self,
        input_ids: torch.Tensor,
        sequence_offsets: torch.Tensor,
        history: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Materialize combined tokens and their positions without updating history."""
        device = input_ids.device
        num_seqs = sequence_offsets.shape[0] - 1
        save_last_tokens = self.n_grams - 1
        total_len = input_ids.shape[0]

        # Compute new sequence_offsets with history
        shifts = torch.arange(num_seqs + 1, device=device) * save_last_tokens
        combined_sequence_offsets = sequence_offsets + shifts

        # Build destination indices for history tokens
        hist_dest_indices = (
            combined_sequence_offsets[:-1].unsqueeze(1)
            + torch.arange(save_last_tokens, device=device).unsqueeze(0)
        ).flatten()

        # Build destination indices for input tokens
        token_positions = torch.arange(total_len, device=device)
        seq_indices = torch.searchsorted(sequence_offsets, token_positions, right=True)
        input_dest_indices = token_positions + seq_indices * save_last_tokens

        # Combine history and input
        combined_ids = torch.empty(
            (total_len + num_seqs * save_last_tokens),
            dtype=input_ids.dtype,
            device=device,
        )
        combined_ids[hist_dest_indices] = history.flatten()
        combined_ids[input_dest_indices] = input_ids

        return combined_ids, input_dest_indices

    def update_history(
        self, combined_ids: torch.Tensor, sequence_offsets: torch.Tensor
    ) -> None:
        """Save each sequence's tail from materialized inputs after hashing."""
        save_last_tokens = self.n_grams - 1
        tail_starts = (
            sequence_offsets[1:]
            + torch.arange(sequence_offsets.shape[0] - 1, device=combined_ids.device)
            * save_last_tokens
        )
        indices = tail_starts.unsqueeze(1) + torch.arange(
            save_last_tokens, device=combined_ids.device
        )
        self.history_tokens = combined_ids[indices]

    @abstractmethod
    def compute_hashes(
        self,
        input_ids: torch.Tensor,
        sequence_offsets: torch.Tensor,
        is_prefill: bool = False,
        *,
        update_history: bool = False,
        context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return per-head indices, optionally updating the inference history."""
