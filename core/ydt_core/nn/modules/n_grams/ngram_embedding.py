from __future__ import annotations

from typing import TYPE_CHECKING

import attrs
import tyro

from ydt_core.adapters import ModuleWithHFStateDictAdapter
from ydt_core.distributed.context_parallel import CPModule
from ydt_core.distributed.context_parallel.halo import prepare_left_halo
from ydt_core.distributed.vocab_parallel_embedding import VocabParallelEmbedding
from ydt_core.nn import flops
from ydt_core.nn.initialization import WeightInitConfig
from ydt_core.nn.modules._base import ModuleBase, ModuleConfigBase
from ydt_core.nn.modules.embedding import TokenEmbedding

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch
    from torch.distributed.device_mesh import DeviceMesh

    from .ngram_hash import NGramHashBase


@attrs.define
class NgramEmbeddingConfigBase[EmbeddingT](ModuleConfigBase[EmbeddingT]):
    """Common table dimensions and initialization for n-gram embeddings."""

    num_embeddings: int = tyro.MISSING
    embedding_dim: int = tyro.MISSING
    n_grams: int = 1
    k_hashes: int = 1
    ngram_vocab_size_base: int = tyro.MISSING
    initialization: WeightInitConfig = attrs.field(
        factory=WeightInitConfig, kw_only=True
    )

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        return flops.FlopCount()


class NgramEmbeddingBase(CPModule, ModuleBase, ModuleWithHFStateDictAdapter):
    """Shared table lookup, context halo, and vocabulary sharding."""

    def __init__(
        self,
        *,
        vocab_size: int,
        embedding_size: int,
        n_grams: int,
        k_hashes: int,
        hash_module: NGramHashBase,
        initialization: WeightInitConfig,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_size = embedding_size
        self.n_grams = n_grams
        self.k_hashes = k_hashes
        if n_grams <= 1:
            raise ValueError("N-gram embeddings require n_grams > 1")
        self.num_hash_heads = (n_grams - 1) * k_hashes
        if k_hashes < 1 or embedding_size % self.num_hash_heads:
            raise ValueError(
                "Embedding size must be divisible by the number of hash heads"
            )
        self.n_gram_embedding_size = embedding_size // self.num_hash_heads
        self.hash_module = hash_module
        self.embedding = TokenEmbedding(
            hash_module.padded_vocab_size,
            self.n_gram_embedding_size,
            initialization=initialization,
        )

    @property
    def is_embedding_vocab_parallel(self) -> bool:
        return isinstance(self.embedding, VocabParallelEmbedding)

    def apply_embedding_vocab_parallelism(
        self,
        embedding_mesh: DeviceMesh,
    ) -> VocabParallelEmbedding:
        """Shard the lookup table over EMBP and route selected rows."""
        if self.is_embedding_vocab_parallel:
            raise RuntimeError("N-gram embedding is already vocab-parallel")
        embedding = VocabParallelEmbedding(self.embedding, embedding_mesh)
        self.embedding = embedding
        return embedding

    def forward(
        self,
        input_ids: torch.Tensor,  # [S]
        sequence_offsets: torch.Tensor,  # [num_sequences + 1]
        is_prefill: bool = True,
        *,
        update_history: bool = False,
        context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            input_ids: Input token IDs [seq_len]
            sequence_offsets: Cumulative sequence lengths [num_sequences + 1].
            is_prefill: If True, clear history
            update_history: Whether to save the new tail for subsequent calls
            context: Explicit token history for CP; does not update inference state.

        Returns:
            N-gram embeddings [seq_len, embedding_dim]
        """
        if self.cp_mesh is not None and self.cp_mesh.size() > 1:
            if not is_prefill:
                raise ValueError(
                    "NGramEmbedding CP does not support cached decoding yet"
                )
            if context is not None:
                raise ValueError("Explicit token context cannot be combined with CP")
            assert self.cp_comm_group is not None
            input_ids, sequence_offsets, context = prepare_left_halo(
                input_ids,
                sequence_offsets,
                self.n_grams - 1,
                self.cp_comm_group,
                padding_value=self.hash_module.history_padding_id,
            )

        hash_indices = self.hash_module.compute_hashes(
            input_ids,
            sequence_offsets,
            is_prefill,
            update_history=update_history,
            context=context,
        )

        # Inductor can multiply int32 row IDs by the row width before widening.
        if self.embedding.weight.numel() >= 2**31:
            hash_indices = hash_indices.long()
        n_gram_embeds = self.embedding(hash_indices)
        n_gram_embeds = n_gram_embeds.flatten(start_dim=1)

        return n_gram_embeds
