# flake8: noqa: F722
"""Shared sparse-attention contracts over packed sequences."""

import abc
import functools
import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, ClassVar, Generic, Literal, Self, TypeVar

import attrs
import tyro
from jaxtyping import Float, Int
from torch import Tensor

from ydt_core.data.batch import SequenceData
from ydt_core.nn.initialization import initialize_linear_normal
from ydt_core.nn.modules.attention._base import (
    AttentionBase,
    AttentionConfigBase,
    AttentionStateCache,
)
from ydt_core.nn.modules.attention.gqa import (
    fill_kv_dim,
    fill_mla_defaults,
    fill_n_kv_heads,
    fill_out_dim,
    fill_qk_norm_defaults,
    fill_rope_defaults,
)
from ydt_core.nn.modules.attention.mask import (
    AttentionMask,
    AttentionMaskConfigRegistry,
    DocumentAttentionMaskConfig,
)
from ydt_core.nn.modules.attention.mla import MultiHeadLatentAttentionConfig
from ydt_core.nn.modules.norm import NormConfigRegistry
from ydt_core.nn.modules.rope import RoPEConfigRegistry

from .selection import SparseSelection

if TYPE_CHECKING:
    from ydt_core.nn.modules.attention.sdpa import SDPABase

    from .sparse_sdpa import SparseSDPABase


@dataclass(frozen=True)
class IndexCacheKey:
    """Identity of an explicitly shared, inference-only index selection."""

    index_group_id: str
    compression_ratio: int
    top_k: int
    sequence_signature: tuple[int, ...]


@dataclass
class SparseAttentionContext:
    """Per-forward selection cache; it never owns graph-bearing tensors."""

    selections: dict[IndexCacheKey, SparseSelection]

    @classmethod
    def empty(cls) -> "SparseAttentionContext":
        return cls(selections={})

    def get(self, key: IndexCacheKey) -> SparseSelection | None:
        return self.selections.get(key)

    def put(self, key: IndexCacheKey, selection: SparseSelection) -> None:
        self.selections[key] = replace(
            selection,
            indices=selection.indices.detach(),
            block_starts=selection.block_starts.detach(),
        )


AttentionModuleT_co = TypeVar(
    "AttentionModuleT_co", bound="SparseAttentionBase", covariant=True
)


@attrs.define(slots=False)
class SparseAttentionConfigBase(
    AttentionConfigBase[AttentionModuleT_co],
    Generic[AttentionModuleT_co],  # noqa: UP046
):
    """Common sparse-attention projection geometry."""

    learnable_sinks: ClassVar[bool] = False
    sliding_window: ClassVar[int | None] = None
    n_heads: int = attrs.field(kw_only=True)
    n_kv_heads: int = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_n_kv_heads, takes_self=True),  # type: ignore[misc, call-overload]
    )
    head_dim: int = attrs.field(kw_only=True)
    kv_dim: int = attrs.field(
        default=tyro.MISSING,
        converter=attrs.Converter(fill_kv_dim, takes_self=True),  # type: ignore[misc, call-overload]
    )
    out_dim: int = attrs.field(
        default=tyro.MISSING,
        converter=attrs.Converter(fill_out_dim, takes_self=True),  # type: ignore[misc, call-overload]
    )
    gated: bool = False
    softmax_scale: float | None = attrs.field(
        default=None,
        kw_only=True,
        validator=attrs.validators.optional(
            attrs.validators.and_(attrs.validators.gt(0), attrs.validators.lt(math.inf))
        ),
    )
    attention_dropout: float = attrs.field(
        default=0.0,
        kw_only=True,
        validator=attrs.validators.and_(attrs.validators.ge(0), attrs.validators.lt(1)),
    )
    mla: MultiHeadLatentAttentionConfig | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(
            attrs.Converter(fill_mla_defaults, takes_self=True)  # type: ignore[misc, call-overload]
        ),
    )
    qk_norm: NormConfigRegistry | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(
            attrs.Converter(fill_qk_norm_defaults, takes_self=True)  # type: ignore[misc, call-overload]
        ),
    )
    rope: RoPEConfigRegistry | None = attrs.field(
        default=None,
        kw_only=True,
        converter=attrs.converters.optional(
            attrs.Converter(fill_rope_defaults, takes_self=True)  # type: ignore[misc, call-overload]
        ),
    )

    attention_mask_config: AttentionMaskConfigRegistry = attrs.field(
        factory=DocumentAttentionMaskConfig
    )
    sparsity_regime: Literal["dense", "sparse"] = "dense"

    @property
    def causal(self) -> bool:
        return True


class SparseAttentionBase(AttentionBase):
    """Sparse-attention contract and shared weight initialization."""

    config: SparseAttentionConfigBase[Self]
    sdpa_impl: "SDPABase"
    sparse_sdpa_impl: "SparseSDPABase"

    def __init__(self, config: SparseAttentionConfigBase[Self]) -> None:
        super().__init__(config)
        self.input_init = functools.partial(
            initialize_linear_normal,
            std=config.initialization.input_std,
        )
        self.output_init = functools.partial(
            initialize_linear_normal,
            std=config.initialization.output_std,
        )

    @abc.abstractmethod
    def forward(
        self,
        x: Float[Tensor, "t {self.config.dim}"],
        /,
        *,
        position_indices: Int[Tensor, " t"] | Int[Tensor, "t 2"] | Int[Tensor, "t 3"],
        max_position_idx: int,
        sequence_data: SequenceData,
        attention_mask: AttentionMask | None = None,
        kv_x: Float[Tensor, "kv_t {self.config.kv_dim}"] | None = None,
        kv_position_indices: Int[Tensor, " kv_t"]
        | Int[Tensor, "kv_t 2"]
        | Int[Tensor, "kv_t 3"]
        | None = None,
        kv_sequence_data: SequenceData | None = None,
        state_cache: AttentionStateCache | None = None,
    ) -> Float[Tensor, "t {self.config.out_dim}"]: ...
