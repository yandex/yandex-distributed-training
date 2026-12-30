"""Shared lookup and execution contract for concrete Engram layers."""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Any, ClassVar

import attrs
import torch
import tyro
from torch.profiler import record_function

from ydt_core.adapters import ModuleWithHFStateDictAdapter
from ydt_core.compile import CompileConfig, CompiledModuleBase
from ydt_core.distributed.context_parallel import CPModule
from ydt_core.experimental.optim.optimizers2d.per_head import PerHeadOptimizer2dModule
from ydt_core.nn.initialization import WeightInitConfig
from ydt_core.nn.modules import replace_if_missing
from ydt_core.nn.modules._base import ModuleBase, ModuleConfigBase
from ydt_core.nn.modules.norm import GroupedRMSNormConfig  # noqa: TC001

if TYPE_CHECKING:
    from ydt_core.data.batch import SequenceData

    from .ngram_embedding import NgramEmbeddingBase


def fill_engram_norm_defaults(
    norm: GroupedRMSNormConfig, self: EngramConfigBase[Any]
) -> GroupedRMSNormConfig:
    return replace_if_missing(
        norm, dim=self.hidden_size, num_branches=self.num_branches
    )


@attrs.define
class EngramConfigBase[EngramT](ModuleConfigBase[EngramT]):
    hidden_size: int = tyro.MISSING
    vocab_size: int = tyro.MISSING
    num_branches: int = attrs.field(default=1, validator=attrs.validators.gt(0))
    hidden_states_norm: GroupedRMSNormConfig = attrs.field(
        default=tyro.constructors.MISSING_NONPROP,
        converter=attrs.Converter(fill_engram_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    key_norm: GroupedRMSNormConfig = attrs.field(
        default=tyro.constructors.MISSING_NONPROP,
        converter=attrs.Converter(fill_engram_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    initialization: WeightInitConfig = attrs.field(
        factory=WeightInitConfig, kw_only=True
    )

    @abc.abstractmethod
    def build_module(
        self, *, ple_layer_index: int = 0, layer_id: int | None = None
    ) -> EngramT: ...


def fill_ngram_embedding_defaults[ConfigT: attrs.AttrsInstance](
    embedding: ConfigT, self: EngramConfigBase[Any]
) -> ConfigT:
    return replace_if_missing(
        embedding, num_embeddings=self.vocab_size, embedding_dim=self.hidden_size
    )


@attrs.define
class EngramCompileConfig(CompileConfig):
    hidden_states_norm: CompileConfig | None = None
    key_norm: CompileConfig | None = None
    output_norm: CompileConfig | None = None


class Engram(
    CPModule,
    CompiledModuleBase[EngramCompileConfig],
    ModuleBase,
    PerHeadOptimizer2dModule,
    ModuleWithHFStateDictAdapter,
):
    """Family-independent lookup returning an update for standard residual addition."""

    residual_dtype: ClassVar[torch.dtype | None] = None
    hf_prefix: ClassVar[str]
    n_gram_embedding: NgramEmbeddingBase

    def __init__(self, config: EngramConfigBase[Any]) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_branches = config.num_branches
        self.streams_size = self.num_branches * self.hidden_size

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        sequence_data: SequenceData,
        is_prefill: bool = True,
        *,
        update_history: bool = False,
    ) -> torch.Tensor:
        sequence_offsets = sequence_data.offsets
        if self.cp_mesh is not None and self.cp_mesh.size() > 1 and not is_prefill:
            raise ValueError("Engram CP does not support cached decoding yet")
        if sequence_offsets is None:
            sequence_offsets = torch.tensor(
                [0, hidden_states.shape[0]], device=hidden_states.device
            )
        with record_function("n_gram_embedding"), self.create_timer("n_gram_embedding"):
            embedding = self.n_gram_embedding(
                input_ids,
                sequence_offsets,
                is_prefill=is_prefill,
                update_history=update_history,
            )
        return self._memory_update(
            hidden_states,
            embedding,
            sequence_offsets,
            is_prefill=is_prefill,
            update_history=update_history,
        )

    @abc.abstractmethod
    def _memory_update(
        self,
        hidden_states: torch.Tensor,
        n_gram_embedding: torch.Tensor,
        sequence_offsets: torch.Tensor,
        *,
        is_prefill: bool,
        update_history: bool,
    ) -> torch.Tensor: ...
