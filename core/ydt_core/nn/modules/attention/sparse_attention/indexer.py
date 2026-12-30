# flake8: noqa: F722
"""Lightning indexer projections, CP key exchange and tiled selection."""

import abc
import functools
from collections.abc import Callable, Sequence
from typing import ClassVar

import attrs
import torch
import tyro
from beartype import beartype
from jaxtyping import Float, Int
from torch import Tensor

from ydt_core.conversion import (
    Combine,
    Conversion,
    HFConversionContext,
    HFConversionMixin,
)
from ydt_core.data.batch import SequenceData
from ydt_core.distributed.context_parallel import CPModule
from ydt_core.distributed.context_parallel.exchange_all_to_all import (
    exchange_a2a,
    plan_a2a,
)
from ydt_core.experimental.optim.optimizers2d.per_head import PerHeadOptimizer2dModule
from ydt_core.jaxtyping import jaxtyped
from ydt_core.nn import flops
from ydt_core.nn.initialization import WeightInitConfig, initialize_linear_normal
from ydt_core.nn.modules import ModuleBase, ModuleConfigBase, replace_if_missing
from ydt_core.nn.modules.attention._base import AttentionCompileConfig
from ydt_core.nn.modules.attention.mla import MultiHeadLatentAttentionConfig
from ydt_core.nn.modules.linear import LinearWithResetParameters
from ydt_core.nn.modules.norm import NormConfigRegistry
from ydt_core.nn.modules.rope import RoPEConfig, RoPEConfigRegistry

from .indexer_scorer_impl import (
    CuTeIndexerScorer,
    IndexerKeyData,
    IndexerScorerImplBase,
    TorchIndexerScorer,
)
from .indexer_topk_impl import CuTeIndexerTopKImpl, IndexerTopKImplBase
from .kernels.cute.indexer._runtime import (
    WORKSPACE_BYTES_PER_SCORE,
    score_width,
    use_paired_score,
)
from .kernels.cute.indexer.api import sparse_indexer
from .kernels.triton.selection import resolve_topk
from .pooler import AvgPoolerConfig, IdentityPooler
from .selection import SparseAttentionLayout, SparseSelection

# Shared by FP32 scores and CuTe top-k scratch, independent of sequence length.
_CUTE_WORKSPACE_BYTES = 2 * 1024**3

# Fused indices address the packed key stream; -1 denotes an unused slot.
FusedIndexerImpl = Callable[
    [
        Float[Tensor, "q h d"],
        Float[Tensor, "c d"],
        Float[Tensor, "q h"] | None,
        SequenceData,
        IndexerKeyData,
        int,
        float,
    ],
    Int[Tensor, "q selected"],
]


def fill_index_norm_defaults(
    norm: NormConfigRegistry, self: "IndexerConfigBase"
) -> NormConfigRegistry:
    return replace_if_missing(norm, dim=self.index_head_dim)


def fill_mla_defaults(
    mla: MultiHeadLatentAttentionConfig, self: "IndexerConfigBase"
) -> MultiHeadLatentAttentionConfig:
    return replace_if_missing(mla, dim=self.dim, bias=False, n_kv_heads=mla.n_heads)


def fill_rope_defaults(
    rope: RoPEConfigRegistry, self: "IndexerConfigBase"
) -> RoPEConfigRegistry:
    return replace_if_missing(rope, dim=self.index_head_dim)


@attrs.define(slots=False)
class IndexerConfigBase(ModuleConfigBase["IndexerBase"], abc.ABC):
    """Shared indexer geometry, modules and selection settings."""

    dim: int = tyro.MISSING
    mla: MultiHeadLatentAttentionConfig | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(
            attrs.Converter(fill_mla_defaults, takes_self=True)  # type: ignore[misc, call-overload]
        ),
    )
    index_head_dim: int = attrs.field(kw_only=True, validator=attrs.validators.gt(0))
    n_index_heads: int = attrs.field(kw_only=True, validator=attrs.validators.gt(0))
    top_k: int = attrs.field(kw_only=True, validator=attrs.validators.gt(0))
    initialization: WeightInitConfig = attrs.field(factory=WeightInitConfig)

    qk_norm: NormConfigRegistry | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(
            attrs.Converter(fill_index_norm_defaults, takes_self=True),  # type: ignore[misc, call-overload]
        ),
    )
    pooler: AvgPoolerConfig | None = None
    rope: RoPEConfigRegistry = attrs.field(
        factory=lambda: RoPEConfig(
            theta=tyro.MISSING, partial_rotary_factor=tyro.MISSING
        ),
        converter=attrs.Converter(fill_rope_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    query_tile_size: int = attrs.field(default=32768, validator=attrs.validators.gt(0))

    @property
    def query_dim(self) -> int:
        return self.dim if self.mla is None else self.mla.q_lora_rank

    @property
    def compression_ratio(self) -> int:
        return self.pooler.ratio if self.pooler is not None else 1


@attrs.define(slots=False)
class LightningIndexerConfig(IndexerConfigBase):
    """Lightning indexer; top_k counts compressed blocks."""

    type: ClassVar[str] = "lightning"
    use_head_weights: bool = False

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        """Count the frozen indexer's projections and scorer forward."""
        workload = flops.FlopWorkload(sequence_lengths)
        visible = sum(
            flops.completed_block_pairs(length, self.compression_ratio)
            for length in sequence_lengths
        )
        query_projection = flops.linear(
            workload.num_tokens,
            self.query_dim,
            self.n_index_heads * self.index_head_dim,
            input_grad=False,
            weight_grad=False,
            precision=precision,
        )
        key_projection = flops.linear(
            workload.num_tokens,
            self.dim,
            self.index_head_dim,
            input_grad=False,
            weight_grad=False,
            precision=precision,
        )
        weight_projection = flops.FlopCount()
        if self.use_head_weights:
            weight_projection = flops.linear(
                workload.num_tokens,
                self.dim,
                self.n_index_heads,
                input_grad=False,
                weight_grad=False,
                precision=precision,
            )
        projections = query_projection + key_projection + weight_projection
        return projections + flops.FlopCount.at_precision(
            flops.gemm(visible, self.index_head_dim, 1, batches=self.n_index_heads),
            0,
            precision,
        )

    def build_module(self) -> "LightningIndexer":
        return LightningIndexer(self)


class IndexerBase(CPModule, ModuleBase, abc.ABC):
    """Own differentiable projections and tiled key selection."""

    def __init__(self, config: IndexerConfigBase) -> None:
        super().__init__()
        self.config = config

    @abc.abstractmethod
    def forward(
        self,
        x: Float[Tensor, "t {self.config.dim}"],
        q_resid: Float[Tensor, "t {self.config.query_dim}"],
        *,
        position_indices: Int[Tensor, " t"] | Int[Tensor, "t 2"] | Int[Tensor, "t 3"],
        max_position_idx: int,
        sequence_data: SequenceData,
    ) -> SparseSelection: ...

    @abc.abstractmethod
    def forward_before_score(
        self,
        x: Float[Tensor, "t {self.config.dim}"],
        q_resid: Float[Tensor, "t {self.config.query_dim}"],
        *,
        position_indices: Int[Tensor, " t"] | Int[Tensor, "t 2"] | Int[Tensor, "t 3"],
        max_position_idx: int,
        sequence_data: SequenceData,
    ) -> tuple[
        Float[Tensor, "t {self.config.n_index_heads} {self.config.index_head_dim}"],
        Float[Tensor, "c {self.config.index_head_dim}"],
        Float[Tensor, "t {self.config.n_index_heads}"] | None,
        IndexerKeyData,
    ]: ...


class LightningIndexer(
    PerHeadOptimizer2dModule,
    IndexerBase,
    HFConversionMixin,
):
    """Own indexer projections, normalization, compression, RoPE and selection."""

    config: LightningIndexerConfig

    def __init__(self, config: LightningIndexerConfig) -> None:
        super().__init__(config)
        self.per_head_projections = {"index_q_proj.weight": (0, config.n_index_heads)}
        input_init = functools.partial(
            initialize_linear_normal, std=config.initialization.input_std
        )
        self.index_q_proj = LinearWithResetParameters(
            config.query_dim,
            config.n_index_heads * config.index_head_dim,
            bias=False,
            reset_parameters_fn=input_init,
        )
        self.index_k_proj = LinearWithResetParameters(
            config.dim,
            config.index_head_dim,
            bias=False,
            reset_parameters_fn=input_init,
        )
        self.weights_proj = (
            LinearWithResetParameters(
                config.dim,
                config.n_index_heads,
                bias=False,
                reset_parameters_fn=input_init,
            )
            if config.use_head_weights
            else None
        )
        self.q_layernorm = (
            config.qk_norm.build_module()
            if config.mla is None and config.qk_norm is not None
            else None
        )
        self.k_layernorm = (
            config.qk_norm.build_module() if config.qk_norm is not None else None
        )
        self.pooler = (
            config.pooler.build_module()
            if config.pooler is not None
            else IdentityPooler()
        )
        self.rope = config.rope.build_module()
        self.scorer_impl: IndexerScorerImplBase = TorchIndexerScorer()
        self.topk_impl: IndexerTopKImplBase = CuTeIndexerTopKImpl(config.n_index_heads)
        self.fused_impl: FusedIndexerImpl | None = None

    def warm_up_buffers(self, *, max_position_idx: int | None = None) -> None:
        self.rope.warm_up_buffers(max_position_idx=max_position_idx)

    def apply_compile(self, config: AttentionCompileConfig) -> None:
        if config.rope is not None:
            self.rope.apply_compile(config.rope)
        if config.qk_norm is not None:
            for norm in (self.q_layernorm, self.k_layernorm):
                if norm is not None:
                    norm.apply_compile(config.qk_norm)

    @jaxtyped(typechecker=beartype)
    def forward_before_score(
        self,
        x: Float[Tensor, "t {self.config.dim}"],
        q_resid: Float[Tensor, "t {self.config.query_dim}"],
        *,
        position_indices: Int[Tensor, " t"] | Int[Tensor, "t 2"] | Int[Tensor, "t 3"],
        max_position_idx: int,
        sequence_data: SequenceData,
    ) -> tuple[
        Float[Tensor, "t {self.config.n_index_heads} {self.config.index_head_dim}"],
        Float[Tensor, "c {self.config.index_head_dim}"],
        Float[Tensor, "t {self.config.n_index_heads}"] | None,
        IndexerKeyData,
    ]:
        x = x.detach()
        index_q = self.index_q_proj(q_resid.detach()).reshape(
            q_resid.shape[0], self.config.n_index_heads, self.config.index_head_dim
        )
        index_k = self.index_k_proj(x)
        if self.q_layernorm is not None:
            index_q = self.q_layernorm(index_q)
        key_positions = position_indices
        if self.cp_comm_group is not None:
            plan = plan_a2a(sequence_data, x.shape[0], self.cp_comm_group)
            index_k, key_positions = exchange_a2a(
                [index_k, position_indices], plan, self.cp_comm_group
            )
            sequence_data = plan.sequence_data
        keys, pooled = self.pooler(
            index_k, sequence_data, position_indices=key_positions
        )
        if self.k_layernorm is not None:
            keys = self.k_layernorm(keys)
        index_q, index_k = self.rope(
            index_q,
            keys.unsqueeze(1),
            position_indices=position_indices,
            kv_position_indices=pooled.position_indices,
            max_position_idx=max_position_idx,
        )
        keys = index_k.squeeze(1)
        key_data = IndexerKeyData(
            sequence_data=pooled.sequence_data,
            sample_ids=pooled.sample_ids,
            source_positions=pooled.source_block_ends,
            prefix_stride=self.config.compression_ratio,
        )
        head_weights = (
            self.weights_proj(x.detach()) if self.weights_proj is not None else None
        )
        return index_q, keys, head_weights, key_data

    @torch.compiler.disable(recursive=False)  # type: ignore[no-untyped-call, misc]
    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        x: Float[Tensor, "t {self.config.dim}"],
        q_resid: Float[Tensor, "t {self.config.query_dim}"],
        *,
        position_indices: Int[Tensor, " t"] | Int[Tensor, "t 2"] | Int[Tensor, "t 3"],
        max_position_idx: int,
        sequence_data: SequenceData,
    ) -> SparseSelection:
        queries, keys, weights, key_data = self.forward_before_score(
            x,
            q_resid,
            position_indices=position_indices,
            max_position_idx=max_position_idx,
            sequence_data=sequence_data,
        )
        plan = (
            plan_a2a(sequence_data, q_resid.shape[0], self.cp_comm_group)
            if self.cp_comm_group is not None
            else None
        )
        query_sequence = sequence_data if plan is None else plan.sequence_data
        query_start = 0 if plan is None else plan.query_offset
        rows = torch.arange(
            query_start,
            query_start + queries.shape[0],
            dtype=torch.int32,
            device=queries.device,
        )
        samples = (
            torch.bucketize(rows, query_sequence.offsets, right=True, out_int32=True)
            - 1
        )
        prefix_start = 0 if plan is None else plan.prefix_start
        global_samples = samples if plan is None else samples + plan.first_doc
        head_scale = self.config.index_head_dim**-0.5
        if self.fused_impl is not None:
            indices = self.fused_impl(
                queries,
                keys,
                weights,
                query_sequence,
                key_data,
                self.config.top_k,
                head_scale,
            )
            return SparseSelection.from_indices(
                indices,
                indices >= 0,
                SparseAttentionLayout(
                    key_data.sample_ids
                    if plan is None
                    else key_data.sample_ids + plan.first_doc,
                    key_data.source_positions
                    if plan is None
                    else key_data.source_positions + prefix_start,
                    global_samples,
                ),
                sequence_data=sequence_data,
                selection_block_size=self.config.compression_ratio,
                query_start=query_start + prefix_start,
            )

        docs = samples
        doc_starts = query_sequence.offsets[docs]
        tokens = rows - doc_starts + 1
        lengths = torch.minimum(
            key_data.sequence_data.lengths[docs], tokens // key_data.prefix_stride
        )
        indices = self._select(
            queries,
            keys,
            weights,
            head_scale=head_scale,
            lengths=lengths,
            samples=samples,
            query_sequence=query_sequence,
            query_start=query_start,
            key_data=key_data,
            global_tokens=int(sequence_data.offsets_cpu[-1]),
        )

        ratio = self.config.compression_ratio
        starts = resolve_topk(
            indices,
            lengths,
            key_data.sequence_data.offsets[docs],
            doc_starts,
            prefix_start=prefix_start,
            prefix_stride=key_data.prefix_stride,
            block_size=ratio,
        )
        tail_lengths = tokens % ratio
        return SparseSelection(
            indices=indices,
            block_starts=starts,
            query_sample_ids=global_samples,
            sequence_data=sequence_data,
            tail_starts=rows + prefix_start + 1 - tail_lengths,
            tail_lengths=tail_lengths,
            selection_block_size=ratio,
            query_start=query_start + prefix_start,
        )

    def _select(
        self,
        queries: Tensor,
        keys: Tensor,
        weights: Tensor | None,
        *,
        head_scale: float,
        lengths: Tensor,
        samples: Tensor,
        query_sequence: SequenceData,
        query_start: int,
        key_data: IndexerKeyData,
        global_tokens: int,
    ) -> Tensor:
        top_k = min(self.config.top_k, keys.shape[0])
        if top_k == 0:
            return queries.new_empty((queries.shape[0], 0), dtype=torch.int32)
        tile_size = self.config.query_tile_size
        tile_elements = min(tile_size, queries.shape[0]) * score_width(
            key_data.sequence_data.max_length, queries.shape[1]
        )
        if (
            isinstance(self.scorer_impl, CuTeIndexerScorer)
            and isinstance(self.topk_impl, CuTeIndexerTopKImpl)
            and (
                tile_elements * WORKSPACE_BYTES_PER_SCORE > _CUTE_WORKSPACE_BYTES
                or use_paired_score(
                    queries, weights, key_data.sequence_data.max_length, top_k
                )
            )
        ):
            return sparse_indexer(
                queries,
                keys,
                query_sequence.offsets,
                key_data.sequence_data.offsets,
                max_seqlen_q=query_sequence.max_length,
                max_seqlen_k=key_data.sequence_data.max_length,
                scale=head_scale,
                head_weights=weights,
                compression_ratio=key_data.prefix_stride,
                topk=top_k,
                query_offset=query_start,
                query_tile_size=tile_size,
                workspace_bytes=_CUTE_WORKSPACE_BYTES,
            )

        indices = torch.empty(
            (queries.shape[0], top_k), dtype=torch.int32, device=queries.device
        )
        int64_index_cast = (
            queries.numel() > 2**31
            or tile_size * (global_tokens // self.config.compression_ratio) > 2**31
            # Alignment pads the row stride, so the largest score offset can
            # exceed the estimate above even when the unpadded width fits.
            or tile_elements > 2**31
        )
        score_buffer = queries.new_empty((tile_elements,), dtype=torch.float32)
        start = 0
        for candidates in self.scorer_impl.score_tiles(
            queries,
            keys,
            weights,
            head_scale=head_scale,
            score=score_buffer,
            lengths=lengths,
            query_sample_ids=samples,
            query_sequence=query_sequence,
            query_start=query_start,
            key_data=key_data,
            tile_size=tile_size,
            int64_index_cast=int64_index_cast,
        ):
            end = start + candidates.shape[0]
            width = candidates.shape[1]
            count = min(top_k, width)
            if count < self.config.top_k and isinstance(
                self.topk_impl, CuTeIndexerTopKImpl
            ):
                # Every visible key fits. resolve_topk masks the invalid suffix.
                indices[start:end] = torch.arange(
                    top_k, device=queries.device, dtype=torch.int32
                )
                start = end
                continue
            if count:
                indices[start:end, :count] = self.topk_impl(
                    candidates, count, lengths=lengths[start:end]
                )
            if count < top_k:
                indices[start:end, count:].fill_(-1)
            start = end
        return indices

    def hf_conversion(self, ctx: HFConversionContext) -> Conversion:
        return Combine(
            self._hf_projections(ctx),
            ctx.module(self.weights_proj, "weights_proj"),
            ctx.module(self.q_layernorm, "q_layernorm"),
            ctx.module(self.k_layernorm, "k_layernorm"),
            ctx.module(self.pooler, "pooler"),
            ctx.module(self.rope, "rope"),
        )

    def _hf_projections(self, ctx: HFConversionContext) -> Conversion:
        return Combine(
            ctx.module(self.index_q_proj, "index_q_proj"),
            ctx.module(self.index_k_proj, "index_k_proj"),
        )
