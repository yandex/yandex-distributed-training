# flake8: noqa: F722
"""Grouped-query sparse attention over packed sequences."""

from collections.abc import Sequence
from typing import Any, ClassVar, Self

import attrs
import torch
from beartype import beartype
from jaxtyping import Float, Int
from torch import Tensor
from torch.distributed.device_mesh import DeviceMesh

from ydt_core.conversion import (
    Combine,
    Conversion,
    HFConversionContext,
    HFConversionMixin,
)
from ydt_core.data.batch import SequenceData
from ydt_core.distributed.context_parallel import CPConfig
from ydt_core.distributed.context_parallel.sparse_sdpa.all_to_all import A2ASparseSDPA
from ydt_core.distributed.context_parallel.sparse_sdpa.ulysses import UlyssesSparseSDPA
from ydt_core.distributed.context_parallel.ulysses import UlyssesSDPA
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_module_factory,
)
from ydt_core.experimental.optim.optimizers2d.per_head import PerHeadOptimizer2dModule
from ydt_core.jaxtyping import jaxtyped
from ydt_core.logging.metrics.metric import ReduceOp
from ydt_core.nn import flops
from ydt_core.nn.modules import replace_if_missing
from ydt_core.nn.modules.attention._base import (
    AttentionCompileConfig,
    AttentionStateCache,
)
from ydt_core.nn.modules.attention.gqa import SigmoidGate, query_projections
from ydt_core.nn.modules.attention.mask import (
    AttentionMask,
    DocumentAttentionMaskConfig,
)
from ydt_core.nn.modules.attention.sdpa import SDPAWithKVCacheBase, TorchSDPA
from ydt_core.nn.modules.linear import LinearWithResetParameters
from ydt_core.nn.modules.rope import RoPEConfigRegistry

from .attention import SparseAttentionBase, SparseAttentionConfigBase
from .indexer import LightningIndexer, LightningIndexerConfig
from .sparse_sdpa import TorchSparseSDPA


def fill_index_rope_defaults(
    rope: RoPEConfigRegistry, self: "GroupedQuerySparseAttentionConfig"
) -> RoPEConfigRegistry:
    attention_rope = self.mla.rope if self.mla is not None else self.rope
    if attention_rope is None:
        raise ValueError("GQSA requires attention RoPE or MLA RoPE")
    return replace_if_missing(
        rope,
        theta=attention_rope.theta,
        partial_rotary_factor=attention_rope.rotary_dim / self.indexer.index_head_dim,
    )


def fill_indexer_defaults(
    indexer: LightningIndexerConfig, self: "GroupedQuerySparseAttentionConfig"
) -> LightningIndexerConfig:
    indexer = replace_if_missing(indexer, dim=self.dim)
    indexer.mla = self.mla
    indexer.initialization = self.initialization
    indexer.rope = fill_index_rope_defaults(indexer.rope, self)
    return indexer


@attrs.define(slots=False)
class GroupedQuerySparseAttentionConfig(
    SparseAttentionConfigBase["GroupedQuerySparseAttention"]
):
    """Grouped-query sparse attention with routing over pooled index keys."""

    type: ClassVar[str] = "GroupedQuerySparseAttention"
    indexer: LightningIndexerConfig = attrs.field(kw_only=True)

    def __attrs_post_init__(self) -> None:
        assert self.attention_dropout == 0.0 or self.sparsity_regime == "dense", (
            "Attention dropout requires dense attention"
        )
        if self.mla is not None and not (
            self.mla.qk_head_dim == self.mla.v_head_dim == self.head_dim
        ):
            raise ValueError(
                "GQSA requires mla.qk_head_dim == mla.v_head_dim == head_dim"
            )
        self.indexer = fill_indexer_defaults(self.indexer, self)

    def build_module(self) -> "GroupedQuerySparseAttention":
        return GroupedQuerySparseAttention(self)

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        """Training self-attention GEMMs over packed documents, including score replay."""
        if self.dim != self.kv_dim:
            raise NotImplementedError(
                "Batch FLOPs currently support self-attention only"
            )
        if type(self.attention_mask_config) is not DocumentAttentionMaskConfig:
            raise NotImplementedError(
                "Only document attention masks have a pair formula"
            )
        workload = flops.FlopWorkload(sequence_lengths)
        rows = workload.num_tokens
        degree = precision.context_parallel_size
        if rows % degree:
            raise ValueError("GQSA token count must be divisible by CP size")
        if (
            self.sparsity_regime == "dense" or precision.gqsa_cp_impl == "ulysses"
        ) and (
            self.n_heads % degree
            or max(self.n_kv_heads, degree) % min(self.n_kv_heads, degree)
        ):
            raise ValueError("GQSA heads must support the configured Ulysses degree")
        width = self.n_heads * self.head_dim
        if self.mla is None:
            total = flops.linear(
                rows, self.dim, width, precision=precision
            ) + 2 * flops.linear(
                rows, self.kv_dim, self.n_kv_heads * self.head_dim, precision=precision
            )
        else:
            total = self.mla.flops_per_batch(sequence_lengths, precision=precision)
        total += flops.linear(rows, width, self.out_dim, precision=precision)
        if self.gated:
            total += flops.linear(rows, self.dim, width, precision=precision)
        if self.sparsity_regime == "dense":
            return total + flops.attention_products(
                workload,
                self.n_heads,
                self.n_kv_heads,
                self.head_dim,
                causal=self.causal,
                precision=precision,
            )
        pairs = flops.gqsa_attention_pairs(
            workload, self.indexer.compression_ratio, self.indexer.top_k
        )
        product = flops.gemm(pairs, self.head_dim, 1, batches=self.n_heads)
        return (
            total
            + flops.FlopCount.at_precision(
                2 * product, 5 * product, precision, model_flops=6 * product
            )
            + self.indexer.flops_per_batch(sequence_lengths, precision=precision)
        )


@pp_module_factory(physical_resource="GPU")
class GroupedQuerySparseAttention(
    HFConversionMixin, PerHeadOptimizer2dModule, SparseAttentionBase
):
    """Grouped-query attention with sparse routes shared by all heads."""

    config: GroupedQuerySparseAttentionConfig
    indexer: LightningIndexer

    def __init__(self, config: GroupedQuerySparseAttentionConfig) -> None:
        super().__init__(config)
        assert config.n_heads > 0 and config.head_dim > 0
        assert config.n_kv_heads > 0 and config.n_heads % config.n_kv_heads == 0
        if config.mla is None:
            self.per_head_projections = {
                "q_proj.weight": (0, config.n_heads),
                "k_proj.weight": (0, config.n_kv_heads),
                "v_proj.weight": (0, config.n_kv_heads),
                "o_proj.weight": (1, config.n_heads),
            }
            self.q_proj = LinearWithResetParameters(
                config.dim,
                config.n_heads * config.head_dim,
                bias=config.bias,
                reset_parameters_fn=self.input_init,
            )
            self.k_proj = LinearWithResetParameters(
                config.kv_dim,
                config.n_kv_heads * config.head_dim,
                bias=config.bias,
                reset_parameters_fn=self.input_init,
            )
            self.v_proj = LinearWithResetParameters(
                config.kv_dim,
                config.n_kv_heads * config.head_dim,
                bias=config.bias,
                reset_parameters_fn=self.input_init,
            )
            assert config.rope is not None
            self.rope = config.rope.build_module()
        else:
            self.per_head_projections = {
                "mla.q_b_proj.weight": (0, config.n_heads),
                "mla.kv_b_proj.weight": (0, config.n_kv_heads),
                "o_proj.weight": (1, config.n_heads),
            }
            if config.rope is not None:
                raise ValueError("MLA applies its own RoPE and requires rope=None")
            if config.qk_norm is not None:
                raise ValueError("MLA does not support outer qk_norm")
            if config.gated:
                raise ValueError("Gated MLA is not supported")
            if config.mla.dim != config.dim:
                raise ValueError("MLA requires mla.dim == dim")
            if config.mla.n_heads != config.n_heads:
                raise ValueError("MLA requires mla.n_heads == n_heads")
            if config.mla.n_kv_heads != config.n_kv_heads:
                raise ValueError("MLA requires mla.n_kv_heads == n_kv_heads")
            self.mla = attrs.evolve(
                config.mla, input_std=config.initialization.input_std
            ).build_module()
        self.o_proj = LinearWithResetParameters(
            config.n_heads * config.head_dim,
            config.out_dim,
            bias=config.output_bias,
            reset_parameters_fn=self.output_init,
        )
        self.q_norm = (
            config.qk_norm.build_module() if config.qk_norm is not None else None
        )
        self.k_norm = (
            config.qk_norm.build_module() if config.qk_norm is not None else None
        )
        if config.gated:
            self.per_head_projections["g_proj.weight"] = (0, config.n_heads)
            self.g_proj = LinearWithResetParameters(
                config.dim,
                config.n_heads * config.head_dim,
                bias=config.bias,
                reset_parameters_fn=self.input_init,
            )
            self.sigmoid_gate = SigmoidGate()
        if config.sparsity_regime == "dense":
            self.sdpa_impl = TorchSDPA(config)
        else:
            self.sparse_sdpa_impl = TorchSparseSDPA(config)
        self.indexer = config.indexer.build_module()
        self.per_head_projections.update(
            {
                f"indexer.{key}": layout
                for key, layout in self.indexer.per_head_projections.items()
            }
        )
        self.indexer.requires_grad_(False)

    def apply_cp(
        self,
        config: CPConfig,
        cp_mesh: DeviceMesh,
        comm_group: torch.distributed.ProcessGroup | None = None,
    ) -> None:
        super().apply_cp(config, cp_mesh, comm_group)
        if self.config.sparsity_regime == "dense":
            self.sdpa_impl = UlyssesSDPA(self.sdpa_impl, cp_mesh)
        elif config.gqsa_cp_impl == "a2a":
            self.sparse_sdpa_impl = A2ASparseSDPA(
                self.sparse_sdpa_impl, cp_mesh, self.cp_comm_group
            )
        else:
            self.sparse_sdpa_impl = UlyssesSparseSDPA(
                self.sparse_sdpa_impl,
                cp_mesh,
                self.cp_comm_group,
                top_k=self.config.indexer.top_k,
            )

    def warm_up_buffers(self, *, max_position_idx: int | None = None) -> None:
        rope = self.rope if self.config.mla is None else self.mla.rope
        rope.warm_up_buffers(max_position_idx=max_position_idx)
        self.indexer.warm_up_buffers(max_position_idx=max_position_idx)

    def apply_compile(self, config: AttentionCompileConfig) -> Self:
        if config.rope is not None:
            rope = self.rope if self.config.mla is None else self.mla.rope
            rope.apply_compile(config.rope)
        if config.qk_norm is not None:
            for norm in (self.q_norm, self.k_norm):
                if norm is not None:
                    norm.apply_compile(config.qk_norm)
        if config.sigmoid_gate is not None:
            assert self.config.gated, "sigmoid_gate compile requires gated=True"
            self.sigmoid_gate.apply_compile(config.sigmoid_gate)
        self.indexer.apply_compile(config)
        return super().apply_compile(config)

    @jaxtyped(typechecker=beartype)
    def _qkv_proj(
        self,
        x: Float[Tensor, "t {self.config.dim}"],
        kv_x: Float[Tensor, "kv {self.config.kv_dim}"],
    ) -> tuple[
        Float[Tensor, "t {self.config.n_heads} {self.config.head_dim}"],
        Float[Tensor, "kv {self.config.n_kv_heads} {self.config.head_dim}"],
        Float[Tensor, "kv {self.config.n_kv_heads} {self.config.head_dim}"],
    ]:
        xq = self.q_proj(x)
        xk = self.k_proj(kv_x)
        xv = self.v_proj(kv_x)
        return (
            xq.view((xq.size(0), self.config.n_heads, self.config.head_dim)),
            xk.view((xk.size(0), self.config.n_kv_heads, self.config.head_dim)),
            xv.view((xv.size(0), self.config.n_kv_heads, self.config.head_dim)),
        )

    @jaxtyped(typechecker=beartype)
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
    ) -> Float[Tensor, "t {self.config.out_dim}"]:
        self.save_activation_stat("input", x, ReduceOp.ABSMAX)
        if state_cache is not None:
            assert self.config.sparsity_regime == "dense" and self.config.mla is None, (
                "A GQSA KV cache requires dense attention without MLA"
            )
            assert isinstance(self.sdpa_impl, SDPAWithKVCacheBase), (
                "The dense GQSA backend does not support a KV cache"
            )
        if self.config.mla is not None and (
            kv_x is not None
            or kv_position_indices is not None
            or kv_sequence_data is not None
        ):
            raise ValueError("MLA does not support separate kv_x")

        selection = None
        q_resid = None
        if self.config.sparsity_regime == "sparse":
            assert (
                kv_x is None
                and kv_sequence_data is None
                and kv_position_indices is None
            ), "GQSA does not support decode regime yet"
            q_resid = x if self.config.mla is None else self.mla.project_q_resid(x)
            with torch.no_grad():
                selection = self.indexer(
                    x=x,
                    q_resid=q_resid,
                    position_indices=position_indices,
                    max_position_idx=max_position_idx,
                    sequence_data=sequence_data,
                )

        if self.config.mla is None:
            q, k, v = self._qkv_proj(x, kv_x=kv_x if kv_x is not None else x)
            if self.q_norm is not None and self.k_norm is not None:
                q = self.q_norm(q)
                k = self.k_norm(k)
            q, k = self.rope(
                q,
                k,
                position_indices=position_indices,
                kv_position_indices=kv_position_indices,
                max_position_idx=max_position_idx,
            )
        else:
            q, k, v = self.mla(
                x,
                position_indices=position_indices,
                max_position_idx=max_position_idx,
                q_resid=q_resid,
            )

        if selection is not None:
            softmax_scale = self.config.softmax_scale or self.config.head_dim**-0.5
            output = self.sparse_sdpa_impl(q, k, v, selection, scale=softmax_scale)
            del selection
        else:
            resolved_kv_sequence_data = (
                sequence_data if kv_sequence_data is None else kv_sequence_data
            )
            dense_sdpa = self.sdpa_impl
            if attention_mask is None and dense_sdpa.requires_attention_mask:
                cp_size = self.cp_mesh.size() if self.cp_mesh is not None else 1
                mask_kv_sequence_data = resolved_kv_sequence_data
                kv_length = k.shape[0] * cp_size
                if state_cache is not None and state_cache.sequence_data is not None:
                    mask_kv_sequence_data = SequenceData.from_lengths(
                        state_cache.sequence_data.lengths_cpu
                        + resolved_kv_sequence_data.lengths_cpu
                    ).to(k.device)
                    kv_length = int(mask_kv_sequence_data.offsets_cpu[-1])
                attention_mask = dense_sdpa.attention_mask_config.build_attention_mask(
                    sequence_offsets=sequence_data.offsets,
                    kv_sequence_offsets=mask_kv_sequence_data.offsets,
                    q_length=q.shape[0] * cp_size,
                    kv_length=kv_length,
                    causal=self.config.causal,
                )
            sdpa_kwargs: dict[str, Any] = (
                {"state_cache": state_cache} if state_cache is not None else {}
            )
            output = dense_sdpa(
                q,
                k,
                v,
                sequence_data,
                resolved_kv_sequence_data,
                attention_mask if dense_sdpa.requires_attention_mask else None,
                dropout_p=self.config.attention_dropout if self.training else 0.0,
                **sdpa_kwargs,
            )
        del q, k, v
        output = output.flatten(1)
        if self.config.gated:
            output = self.sigmoid_gate(output, self.g_proj(x))
        output = self.o_proj(output)
        self.save_activation_stat("output", output, ReduceOp.ABSMAX)
        return output

    def hf_conversion(self, ctx: HFConversionContext) -> Conversion:
        if self.config.mla is not None:
            return Combine(
                ctx.module(self.mla, "mla", ""),
                ctx.module(self.o_proj, "o_proj", weight_dim=1),
                ctx.module(self.indexer, "indexer"),
            )
        return Combine(
            query_projections(self, ctx, self.config.gated, self.config.n_heads),
            ctx.module(self.q_norm, "q_norm"),
            ctx.module(self.k_norm, "k_norm"),
            ctx.module(self.indexer, "indexer"),
        )
