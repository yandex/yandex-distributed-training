from collections.abc import Sequence

import attrs
import torch
import torch.nn as nn
import tyro

from ydt_core.experimental.distributed.pipeline_parallel.common import EMBEDDING_TAG
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_module_factory,
)
from ydt_core.nn import flops
from ydt_core.nn.initialization import WeightInitConfig, initialize_tensor_normal

from . import ModuleConfigBase


@pp_module_factory(physical_resource="GPU", op_name=EMBEDDING_TAG)
class TokenEmbedding(nn.Embedding):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        initialization: WeightInitConfig,
    ) -> None:
        self.initialization = initialization
        super().__init__(num_embeddings, embedding_dim)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        initialize_tensor_normal(
            self.weight,
            std=self.initialization.input_std,
        )


@attrs.define(slots=False)
class EmbeddingConfig(ModuleConfigBase[TokenEmbedding]):
    num_embeddings: int = tyro.MISSING
    embedding_dim: int = tyro.MISSING
    initialization: WeightInitConfig = attrs.field(
        factory=WeightInitConfig,
        kw_only=True,
    )

    def build_module(self) -> TokenEmbedding:
        return TokenEmbedding(
            num_embeddings=self.num_embeddings,
            embedding_dim=self.embedding_dim,
            initialization=self.initialization,
        )

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        return flops.FlopCount()
