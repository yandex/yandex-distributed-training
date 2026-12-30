from __future__ import annotations

from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import torch
from tokenizers import Regex, normalizers

from ydt_core.nn.modules.n_grams.deepseek.kernels.hash import hash_tokens
from ydt_core.nn.modules.n_grams.ngram_hash import NGramHashBase

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerFast


def build_compressed_token_map(tokenizer: PreTrainedTokenizerFast) -> list[int]:
    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    backend = tokenizer.backend_tokenizer
    keys: dict[str, int] = {}
    lookup = []
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        key = (
            backend.id_to_token(token_id)
            if "\ufffd" in text
            else normalizer.normalize_str(text) or text
        )
        if key is None:
            raise ValueError(
                f"Tokenizer has no raw representation for token {token_id}"
            )
        lookup.append(keys.setdefault(key, len(keys)))
    return lookup


class DeepSeekNGramHash(NGramHashBase):
    token_map: torch.Tensor

    def __init__(
        self,
        *,
        token_map: list[int],
        layer_id: int,
        vocab_size: int,
        n_grams: int,
        k_hashes: int,
        ngram_vocab_size_base: int,
        ple_layer_index: int,
        pad_token_id: int,
        backend: Literal["torch", "tilelang"] = "torch",
    ):
        if len(token_map) != vocab_size or min(token_map, default=-1) < 0:
            raise ValueError(
                "DeepSeek Engram requires a nonnegative compressed ID for every token"
            )
        if not 0 <= pad_token_id < vocab_size:
            raise ValueError(
                "DeepSeek Engram pad_token_id must be in the token vocabulary"
            )
        self._token_map_values = tuple(token_map)
        self.deepseek_backend = backend
        self.layer_id = layer_id
        self.pad_token_id = pad_token_id
        self.compressed_vocab_size = max(token_map) + 1
        self.compressed_pad_id = token_map[pad_token_id]
        super().__init__(
            vocab_size=vocab_size,
            n_grams=n_grams,
            k_hashes=k_hashes,
            ngram_vocab_size_base=ngram_vocab_size_base,
            ple_layer_index=ple_layer_index,
            make_ngram_vocab_size_divisible_by=1,
            history_padding_id=-1,
        )
        self.register_buffer("token_map", torch.empty(vocab_size, dtype=torch.long))
        self.reset_parameters()
        if (
            backend == "tilelang"
            and max(self.compressed_vocab_size, self.padded_vocab_size) >= 2**31
        ):
            raise ValueError(
                "TileLang Engram hashing requires token and table indices below 2**31"
            )

    def reset_parameters(self) -> None:
        super().reset_parameters()
        self.token_map.copy_(
            torch.tensor(
                self._token_map_values,
                dtype=torch.long,
                device=self.token_map.device,
            )
        )
        bound = max(1, (((1 << 63) - 1) // self.compressed_vocab_size) // 2)
        values = np.random.default_rng(10007 * self.layer_id).integers(
            0,
            bound,
            size=self.n_grams,
            dtype=np.int64,
        )
        self.layer_multipliers.copy_(
            torch.tensor(values * 2 + 1, device=self.layer_multipliers.device)
        )

    def checkpoint_state_dict(self, device: torch.device) -> dict[str, torch.Tensor]:
        # Offline checkpoint conversion can leave this module on meta.
        with torch.device(device):
            materialized = DeepSeekNGramHash(
                token_map=list(self._token_map_values),
                layer_id=self.layer_id,
                vocab_size=self.vocab_size,
                n_grams=self.n_grams,
                k_hashes=self.k_hashes,
                ngram_vocab_size_base=self.ngram_vocab_size_base,
                ple_layer_index=self.ple_layer_index,
                pad_token_id=self.pad_token_id,
                backend=self.deepseek_backend,
            )
        return materialized.state_dict()

    def compute_hashes(
        self,
        input_ids: torch.Tensor,
        sequence_offsets: torch.Tensor,
        is_prefill: bool = True,
        *,
        update_history: bool = False,
        context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # -1 denotes absent history, never an index into the token map.
        compressed = torch.where(
            input_ids >= 0, self.token_map[input_ids.clamp_min(0)], -1
        )
        if context is not None:
            context = torch.where(
                context >= 0, self.token_map[context.clamp_min(0)], -1
            )
        history = self.prepare_history(
            compressed, sequence_offsets, is_prefill, context=context
        )
        combined, destinations = self._prepare_hash_inputs(
            compressed, sequence_offsets, history
        )
        if self.deepseek_backend == "tilelang":
            if not input_ids.is_cuda:
                raise ValueError("TileLang Engram hashing requires CUDA tensors")
            result = cast(
                "torch.Tensor",
                hash_tokens(
                    combined,
                    destinations,
                    self.layer_multipliers.contiguous(),
                    self.heads_vocab_sizes.contiguous(),
                    self.heads_offsets.contiguous(),
                    self.compressed_pad_id,
                ),
            )
        else:
            blocked = torch.zeros_like(destinations, dtype=torch.bool)
            rolling = torch.zeros_like(destinations)
            hashes = []
            for shift in range(self.n_grams):
                tokens = combined[destinations - shift]
                blocked = blocked | (tokens == -1)
                tokens = torch.where(blocked, self.compressed_pad_id, tokens)
                rolling = torch.bitwise_xor(
                    rolling, tokens * self.layer_multipliers[shift]
                )
                if shift:
                    hashes.append(
                        rolling[:, None] % self.heads_vocab_sizes[shift - 1]
                        + self.heads_offsets[shift - 1]
                    )
            result = torch.cat(hashes, dim=-1)
        if update_history and context is None:
            self.update_history(combined, sequence_offsets)
        return result
