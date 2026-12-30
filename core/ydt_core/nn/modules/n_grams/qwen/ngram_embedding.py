"""N-gram embeddings backed by one table of concatenated hash heads."""

from __future__ import annotations

from typing import Literal

import attrs
import torch

from ydt_core.hf_format import HFFormat
from ydt_core.nn.modules.n_grams.ngram_embedding import (
    NgramEmbeddingBase,
    NgramEmbeddingConfigBase,
)

from .hash import QwenNGramHash


@attrs.define
class QwenNGramEmbeddingConfig(NgramEmbeddingConfigBase["QwenNGramEmbedding"]):
    """Configuration for QwenNGramEmbedding module.

    Note: num_embeddings, embedding_dim, and ngram_vocab_size_base are required
    fields set from external sources (not CLI). All other fields have defaults.

    Args:
        num_embeddings: Vocabulary size.
        embedding_dim: Size of hidden state.
        n_grams: Maximum n-gram order (default: 1, meaning no n-grams).
        k_hashes: Number of hashes per n-gram.
        ngram_vocab_size_base: Base size for per-head N-gram vocabularies.
        make_ngram_vocab_size_divisible_by: Alignment of the physical table size.
        eos_token_id: Token used for missing context and to delimit documents.
        seed: Seed used to derive Qwen-compatible positional hash multipliers.
        backend: Hash implementation, either "triton" (default) or "torch".
    """

    make_ngram_vocab_size_divisible_by: int = attrs.field(default=128)
    eos_token_id: int = attrs.field(default=0)
    seed: int = 1234
    split_ngram_parts: int = attrs.field(default=1, validator=attrs.validators.gt(0))
    backend: Literal["triton", "torch"] = "triton"

    def build_module(self, *, ple_layer_index: int = 0) -> QwenNGramEmbedding:
        """Build QwenNGramEmbedding module from this config."""
        return QwenNGramEmbedding(self, ple_layer_index=ple_layer_index)


class QwenNGramEmbedding(NgramEmbeddingBase):
    """Qwen n-gram embeddings backed by one concatenated table."""

    hash_module: QwenNGramHash

    def __init__(
        self, config: QwenNGramEmbeddingConfig, *, ple_layer_index: int = 0
    ) -> None:
        super().__init__(
            vocab_size=config.num_embeddings,
            embedding_size=config.embedding_dim,
            n_grams=config.n_grams,
            k_hashes=config.k_hashes,
            hash_module=QwenNGramHash(
                vocab_size=config.num_embeddings,
                n_grams=config.n_grams,
                k_hashes=config.k_hashes,
                make_ngram_vocab_size_divisible_by=config.make_ngram_vocab_size_divisible_by,
                eos_token_id=config.eos_token_id,
                ngram_vocab_size_base=config.ngram_vocab_size_base,
                ple_layer_index=ple_layer_index,
                seed=config.seed,
                backend=config.backend,
            ),
            initialization=config.initialization,
        )
        self.config = config
        if self.hash_module.padded_vocab_size % config.split_ngram_parts:
            raise ValueError(
                "N-gram embedding rows must be divisible by split_ngram_parts"
            )

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, torch.Tensor]:
        if any(key.startswith("ngram_embedding.") for key in state_dict):
            state_dict = self.embedding_from_hf(state_dict)
        return {
            **{
                f"embedding.{fqn.removeprefix('ngram_embedding.')}": tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith("ngram_embedding.")
            },
            **{
                f"hash_module.{fqn}": tensor
                for fqn, tensor in self.hash_module.convert_state_dict_from_hf(
                    state_dict, hf_format=hf_format
                ).items()
            },
        }

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, torch.Tensor]:
        result = {
            **{
                f"ngram_embedding.{fqn.removeprefix('embedding.')}": tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith("embedding.")
            },
            **self.hash_module.convert_state_dict_to_hf(
                {
                    fqn.removeprefix("hash_module."): tensor
                    for fqn, tensor in state_dict.items()
                    if fqn.startswith("hash_module.")
                },
                hf_format=hf_format,
            ),
        }
        if "ngram_embedding.weight" in result:
            result = self.embedding_to_hf(result)
        return result

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> tuple[str, ...]:
        return (
            *self.hf_embedding_keys(),
            *self.hash_module.hf_fqns(hf_format=hf_format),
        )

    def hf_fqn_to_shard_dim_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        return {
            **dict.fromkeys(self.hf_embedding_keys(), 0),
            **self.hash_module.hf_fqn_to_shard_dim_mapping(hf_format=hf_format),
        }

    def hf_embedding_keys(self) -> tuple[str, ...]:
        if self.config.split_ngram_parts == 1:
            return ("ngram_embedding.weight",)
        return tuple(
            f"ngram_embedding.shard_{index}.weight"
            for index in range(self.config.split_ngram_parts)
        )

    def embedding_from_hf(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        result = state_dict.copy()
        weight_key = "ngram_embedding.weight"
        shard_keys = {key for key in result if key.startswith("ngram_embedding.shard_")}
        if weight_key in result:
            if shard_keys:
                raise ValueError(
                    "Both split and unsplit N-gram embedding weights supplied"
                )
            weight = result[weight_key]
        else:
            expected = self.hf_embedding_keys()
            if shard_keys != set(expected):
                raise ValueError(
                    "N-gram embedding shards do not match split_ngram_parts"
                )
            shards = [result.pop(key) for key in expected]
            shape = (
                self.embedding.num_embeddings // self.config.split_ngram_parts,
                self.embedding.embedding_dim,
            )
            if any(shard.shape != shape for shard in shards):
                raise ValueError("Invalid N-gram embedding shard shape")
            if any(shard.dtype != shards[0].dtype for shard in shards):
                raise ValueError("N-gram embedding shards must have the same dtype")
            weight = torch.cat(shards, dim=0)
        if weight.shape != self.embedding.weight.shape:
            raise ValueError("Invalid N-gram embedding weight shape")
        result[weight_key] = weight
        return result

    def embedding_to_hf(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        result = state_dict.copy()
        weight = result.pop("ngram_embedding.weight")
        if weight.shape != self.embedding.weight.shape:
            raise ValueError("Invalid N-gram embedding weight shape")
        result.update(
            zip(
                self.hf_embedding_keys(),
                weight.chunk(self.config.split_ngram_parts, dim=0),
                strict=True,
            )
        )
        return result
