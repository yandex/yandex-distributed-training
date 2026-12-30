"""Qwen n-gram hashing with Torch and fused Triton implementations."""

from typing import Literal

import torch

from ydt_core.hf_format import HFFormat
from ydt_core.nn.modules.n_grams.ngram_hash import NGramHashBase

from .kernels.ngram_hash_kernel import compute_hashes_triton, update_history_triton

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PLE_LAYER_SEED_STRIDE = 10007


def _splitmix64(value: int) -> int:
    """Apply the SplitMix64 mixer used by Qwen4 to an unsigned 64-bit value."""
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def build_layer_multipliers(
    vocab_size: int,
    n_grams: int,
    ple_layer_index: int,
    seed: int,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build Qwen4-compatible odd multipliers for positional XOR hashing."""
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PLE_LAYER_SEED_STRIDE * ple_layer_index
    return torch.tensor(
        [
            2
            * (
                _splitmix64((base_seed + _SPLITMIX_GAMMA * (position + 1)) & _MASK64)
                % half_bound
            )
            + 1
            for position in range(n_grams)
        ],
        dtype=torch.long,
        device=device,
    )


class QwenNGramHash(NGramHashBase):
    """Qwen positional XOR hashing with EOS document boundaries."""

    def __init__(
        self,
        vocab_size: int,
        n_grams: int,
        k_hashes: int,
        *,
        make_ngram_vocab_size_divisible_by: int = 128,
        eos_token_id: int = 0,
        ngram_vocab_size_base: int = 2_000_000,
        ple_layer_index: int = 0,
        seed: int = 1234,
        backend: Literal["triton", "torch"] = "triton",
    ):
        super().__init__(
            vocab_size=vocab_size,
            n_grams=n_grams,
            k_hashes=k_hashes,
            history_padding_id=eos_token_id,
            make_ngram_vocab_size_divisible_by=make_ngram_vocab_size_divisible_by,
            ngram_vocab_size_base=ngram_vocab_size_base,
            ple_layer_index=ple_layer_index,
        )
        self.eos_token_id = eos_token_id
        self.seed = seed
        self.backend = backend
        self.reset_parameters()

    def reset_parameters(self) -> None:
        super().reset_parameters()
        self.layer_multipliers.copy_(
            build_layer_multipliers(
                vocab_size=self.vocab_size,
                n_grams=self.n_grams,
                ple_layer_index=self.ple_layer_index,
                seed=self.seed,
                device=self.layer_multipliers.device,
            )
        )

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, torch.Tensor]:
        return {
            **{
                fqn.removeprefix("ngram_"): tensor.reshape(
                    self.n_grams - 1, self.k_hashes
                )
                for fqn, tensor in state_dict.items()
                if fqn == "ngram_heads_vocab_sizes"
            },
            **{
                fqn.removeprefix("ngram_"): tensor.reshape(
                    self.n_grams - 1, self.k_hashes
                )
                for fqn, tensor in state_dict.items()
                if fqn == "ngram_heads_offsets"
            },
            **{
                fqn: tensor
                for fqn, tensor in state_dict.items()
                if fqn == "layer_multipliers"
            },
        }

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, torch.Tensor]:
        return {
            **{
                f"ngram_{fqn}": tensor.flatten()
                for fqn, tensor in state_dict.items()
                if fqn == "heads_vocab_sizes"
            },
            **{
                f"ngram_{fqn}": tensor.flatten()
                for fqn, tensor in state_dict.items()
                if fqn == "heads_offsets"
            },
            **{
                fqn: tensor.flatten()
                for fqn, tensor in state_dict.items()
                if fqn == "layer_multipliers"
            },
        }

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> tuple[str, ...]:
        return ("ngram_heads_vocab_sizes", "ngram_heads_offsets", "layer_multipliers")

    def hf_fqn_to_shard_dim_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        return dict.fromkeys(self.hf_fqns(hf_format=hf_format), 0)

    def _hash_ngrams(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute hashes for all n-grams.

        Args:
            input_ids: Input token IDs [S]

        Returns:
            Hash indices [S, total_hashes] where total_hashes = (n_grams - 1) * k_hashes
        """
        device = input_ids.device

        result = torch.empty(
            input_ids.shape[0],
            self.n_grams - 1,
            self.k_hashes,
            dtype=torch.long,
            device=device,
        )

        mixed_ids = input_ids * self.layer_multipliers[0]
        is_eos = input_ids == self.eos_token_id
        crossed_eos = torch.zeros_like(is_eos)
        for position in range(1, self.n_grams):
            # Reuse the shorter n-gram hash for the same ending token.
            crossed_eos = crossed_eos[1:] | is_eos[:-position]
            previous_ids = torch.where(
                crossed_eos, self.eos_token_id, input_ids[:-position]
            )
            mixed_ids = torch.bitwise_xor(
                mixed_ids[1:], previous_ids * self.layer_multipliers[position]
            )
            moduli = self.heads_vocab_sizes[position - 1]
            hashes = torch.remainder(mixed_ids.unsqueeze(-1), moduli.unsqueeze(0))

            offsets = self.heads_offsets[position - 1]
            result[position:, position - 1] = hashes + offsets.unsqueeze(0)

        return result.view(-1, self.total_hashes)

    def compute_hashes(
        self,
        input_ids: torch.Tensor,  # [S]
        sequence_offsets: torch.Tensor,  # [num_sequences + 1]
        is_prefill: bool = False,
        *,
        update_history: bool = False,
        context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute n-gram hashes.

        Args:
            input_ids: Input token IDs [S]
            sequence_offsets: Cumulative sequence lengths [num_sequences + 1]
            is_prefill: If True, clear history buffer
            update_history: Whether to save the new tail for subsequent calls
            context: Explicit token history; leaves the inference cache unchanged.

        Returns:
            Hash indices [S, total_hashes]
        """
        # Qwen hashes token ids in signed int64. In particular, multiplying an
        # int32 tensor by a scalar int64 multiplier still produces int32 in
        # PyTorch and would overflow before the XOR.
        input_ids = input_ids.long()
        history = self.prepare_history(
            input_ids, sequence_offsets, is_prefill, context=context
        )

        if self.backend == "triton":
            input_ids = input_ids.contiguous()
            sequence_offsets = sequence_offsets.contiguous()
            history = history.contiguous()
            output_triton = compute_hashes_triton(
                input_ids=input_ids,
                sequence_offsets=sequence_offsets,
                heads_vocab_sizes=self.heads_vocab_sizes.unsqueeze(0),
                heads_offsets=self.heads_offsets.unsqueeze(0),
                layer_multipliers=self.layer_multipliers.unsqueeze(0),
                history=history.unsqueeze(0),
                n_grams=self.n_grams,
                k_hashes=self.k_hashes,
                eos_token_id=self.eos_token_id,
            )

            if update_history and context is None:
                self.history_tokens = update_history_triton(
                    input_ids, sequence_offsets, history.unsqueeze(0)
                ).squeeze(0)
            return output_triton.squeeze(0)

        if self.backend != "torch":
            raise ValueError(f"Unsupported N-gram hash backend: {self.backend!r}")

        combined_ids, input_indices = self._prepare_hash_inputs(
            input_ids, sequence_offsets, history
        )

        result = (
            input_ids.new_empty((0, self.total_hashes))
            if input_ids.numel() == 0
            else self._hash_ngrams(combined_ids)[input_indices, :]
        )
        if update_history and context is None:
            self.update_history(combined_ids, sequence_offsets)
        return result
