from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import attrs

from ydt_core.hf_format import HFFormat
from ydt_core.nn.modules.n_grams.ngram_embedding import (
    NgramEmbeddingBase,
    NgramEmbeddingConfigBase,
)

from .hash import DeepSeekNGramHash

if TYPE_CHECKING:
    import torch


@attrs.define
class DeepSeekNgramEmbeddingConfig(NgramEmbeddingConfigBase["DeepSeekNgramEmbedding"]):
    compressed_token_map: list[int] = attrs.field(kw_only=True)
    n_grams: int = 3
    backend: Literal["torch", "tilelang"] = "torch"
    pad_token_id: int = 2

    def build_module(
        self, *, ple_layer_index: int = 0, layer_id: int | None = None
    ) -> DeepSeekNgramEmbedding:
        return DeepSeekNgramEmbedding(
            self, ple_layer_index=ple_layer_index, layer_id=layer_id
        )


class DeepSeekNgramEmbedding(NgramEmbeddingBase):
    """V4.1 compressed-token hashing and unpadded prime-bucket lookup."""

    hash_module: DeepSeekNGramHash

    def __init__(
        self,
        config: DeepSeekNgramEmbeddingConfig,
        *,
        ple_layer_index: int = 0,
        layer_id: int | None = None,
    ) -> None:
        if layer_id is None or layer_id < 0:
            raise ValueError(
                "DeepSeek Engram hashing requires the actual transformer layer_id"
            )
        super().__init__(
            vocab_size=config.num_embeddings,
            embedding_size=config.embedding_dim,
            n_grams=config.n_grams,
            k_hashes=config.k_hashes,
            hash_module=DeepSeekNGramHash(
                token_map=config.compressed_token_map,
                layer_id=layer_id,
                vocab_size=config.num_embeddings,
                n_grams=config.n_grams,
                k_hashes=config.k_hashes,
                ngram_vocab_size_base=config.ngram_vocab_size_base,
                ple_layer_index=ple_layer_index,
                pad_token_id=config.pad_token_id,
                backend=config.backend,
            ),
            initialization=config.initialization,
        )
        self.config = config

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, torch.Tensor]:
        if "embed.weight" not in state_dict:
            return {}
        weight = state_dict["embed.weight"]
        return {
            "embedding.weight": weight,
            **{
                f"hash_module.{key}": value
                for key, value in self.hash_module.checkpoint_state_dict(
                    weight.device
                ).items()
            },
        }

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, torch.Tensor]:
        return (
            {"embed.weight": state_dict["embedding.weight"]}
            if "embedding.weight" in state_dict
            else {}
        )

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> tuple[str, ...]:
        return ("embed.weight",)
