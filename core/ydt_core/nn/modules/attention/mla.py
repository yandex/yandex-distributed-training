# flake8: noqa: F722
import functools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, Generic, Self, TypeVar

import attrs
import torch
import tyro
from beartype import beartype
from jaxtyping import Float, jaxtyped
from torch import Tensor

from ydt_core.data.batch import SequenceData
from ydt_core.data.utils import zipcat_tensors
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_module_factory,
)
from ydt_core.nn import flops
from ydt_core.nn.initialization import BASE_INIT_STD, initialize_linear_normal
from ydt_core.nn.modules import (
    ModuleBase,
    ModuleConfigBase,
    replace_if_missing,
)
from ydt_core.nn.modules.linear import LinearWithResetParameters
from ydt_core.nn.modules.norm import RMSNorm, RMSNormConfig
from ydt_core.nn.modules.rope import (
    RoPE,
    RoPEConfigBase,
    RoPEConfigRegistry,
    YaRNRoPEConfig,
)


def fill_rope_defaults[RoPEConfigT: RoPEConfigBase[RoPE]](
    rope: RoPEConfigT,
    self: "MultiHeadLatentAttentionConfigBase[MultiHeadLatentAttention]",
) -> RoPEConfigT:
    return replace_if_missing(rope, dim=self.qk_rope_head_dim)


def fill_out_dim(
    out_dim: int,
    self: "MultiHeadLatentAttentionConfigBase[MultiHeadLatentAttention]",
) -> int:
    if out_dim is tyro.MISSING:
        out_dim = self.dim
    return out_dim


AttentionModuleT_co = TypeVar(
    "AttentionModuleT_co", bound="MultiHeadLatentAttention", covariant=True
)


@dataclass
class MLACache:
    kv_latent: Tensor | None = None
    k_rot: Tensor | None = None
    sequence_data: SequenceData | None = None

    def update(
        self, kv_latent: Tensor, k_rot: Tensor, sequence_data: SequenceData
    ) -> tuple[Tensor, Tensor]:
        initialized = (
            self.kv_latent is not None,
            self.k_rot is not None,
            self.sequence_data is not None,
        )

        if any(initialized) and not all(initialized):
            raise ValueError("MLACache must be empty or fully initialized")

        if all(initialized):
            assert self.kv_latent is not None
            assert self.k_rot is not None
            assert self.sequence_data is not None

            kv_latent = zipcat_tensors(
                self.kv_latent, kv_latent, self.sequence_data, sequence_data
            )
            k_rot = zipcat_tensors(self.k_rot, k_rot, self.sequence_data, sequence_data)
            sequence_data = SequenceData.from_lengths(
                self.sequence_data.lengths_cpu + sequence_data.lengths_cpu
            ).to(self.sequence_data.lengths.device)

        self.kv_latent = kv_latent
        self.k_rot = k_rot
        self.sequence_data = sequence_data

        return kv_latent, k_rot


@attrs.define(slots=False)
class MultiHeadLatentAttentionConfigBase(
    ModuleConfigBase[AttentionModuleT_co],
    Generic[AttentionModuleT_co],  # noqa: UP046
):
    dim: int = tyro.MISSING
    bias: bool = tyro.MISSING
    n_heads: int = attrs.field(kw_only=True)
    n_kv_heads: int = attrs.field(default=tyro.MISSING, kw_only=True)
    q_lora_rank: int = attrs.field(kw_only=True)
    kv_lora_rank: int = attrs.field(kw_only=True)
    qk_nope_head_dim: int = attrs.field(kw_only=True)
    qk_rope_head_dim: int = attrs.field(kw_only=True)
    v_head_dim: int = attrs.field(kw_only=True)
    rope: RoPEConfigBase[RoPE] | None = None
    norm_eps: float = attrs.field(default=1e-5)
    input_std: float = attrs.field(default=BASE_INIT_STD, kw_only=True)
    mscale_all_dim: float = attrs.field(default=0.0, validator=attrs.validators.ge(0))
    query_scaling_beta: float = attrs.field(
        default=0.0, validator=attrs.validators.ge(0)
    )
    original_max_position_embeddings: int = attrs.field(
        default=8192, validator=attrs.validators.gt(0)
    )

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        """Four Q/KV compression/expansion linears, each with two adjoint GEMMs.

        The GQA wrapper owns attention and the H*value_dim output projection.
        Absorbed decoding is not training.
        """
        if self.n_heads % self.n_kv_heads:
            raise ValueError("MLA KV heads must divide query heads")
        if self.rope is None or self.rope.dim != self.qk_rope_head_dim:
            raise ValueError("MLA requires RoPE matching qk_rope_head_dim")
        rows = sum(sequence_lengths)
        return sum(
            (
                flops.linear(rows, in_dim, out_dim, precision=precision)
                for in_dim, out_dim in (
                    (self.dim, self.q_lora_rank),
                    (self.q_lora_rank, self.n_heads * self.qk_head_dim),
                    (self.dim, self.kv_lora_rank + self.qk_rope_head_dim),
                    (
                        self.kv_lora_rank,
                        self.n_kv_heads * (self.qk_nope_head_dim + self.v_head_dim),
                    ),
                )
            ),
            flops.FlopCount(),
        )


@attrs.define(slots=False)
class MultiHeadLatentAttentionConfig(
    MultiHeadLatentAttentionConfigBase["MultiHeadLatentAttention"]
):
    type: ClassVar = "MultiHeadLatentAttention"

    rope: RoPEConfigRegistry = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_rope_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def build_module(self) -> "MultiHeadLatentAttention":
        return MultiHeadLatentAttention(self)


@pp_module_factory(physical_resource="GPU")
class MultiHeadLatentAttention(ModuleBase):
    config: MultiHeadLatentAttentionConfigBase[Self]

    def __init__(self, config: MultiHeadLatentAttentionConfigBase[Self]):
        super().__init__()
        self.config = config

        if config.n_kv_heads is tyro.MISSING:
            raise ValueError("MLA requires n_kv_heads to be specified")

        if config.n_kv_heads <= 0 or config.n_heads % config.n_kv_heads != 0:
            raise ValueError("MLA requires positive n_kv_heads dividing n_heads")

        input_reset = functools.partial(
            initialize_linear_normal,
            std=config.input_std,
        )

        self.q_a_proj = LinearWithResetParameters(
            config.dim,
            config.q_lora_rank,
            bias=config.bias,
            reset_parameters_fn=input_reset,
        )
        self.q_a_layernorm = RMSNorm(
            RMSNormConfig(dim=config.q_lora_rank, eps=config.norm_eps)
        )
        self.q_b_proj = LinearWithResetParameters(
            config.q_lora_rank,
            config.n_heads * config.qk_head_dim,
            bias=False,
            reset_parameters_fn=input_reset,
        )

        self.kv_a_proj_with_mqa = LinearWithResetParameters(
            config.dim,
            config.kv_lora_rank + config.qk_rope_head_dim,
            bias=config.bias,
            reset_parameters_fn=input_reset,
        )
        self.kv_a_layernorm = RMSNorm(
            RMSNormConfig(dim=config.kv_lora_rank, eps=config.norm_eps)
        )
        self.kv_b_proj = LinearWithResetParameters(
            config.kv_lora_rank,
            config.n_kv_heads * (config.qk_nope_head_dim + config.v_head_dim),
            bias=False,
            reset_parameters_fn=input_reset,
        )

        if config.rope is None:
            raise ValueError("MLA requires a RoPE config")

        self.rope = config.rope.build_module()
        self.attention_scale = 1.0
        if config.mscale_all_dim:
            if not isinstance(config.rope, YaRNRoPEConfig):
                raise ValueError("MLA mscale_all_dim requires YaRN")
            if not config.rope.disable_attention_scaling:
                raise ValueError(
                    "Disable rotary attention scaling when scaling all MLA dimensions"
                )
            self.attention_scale = (
                1 + 0.1 * config.mscale_all_dim * math.log(config.rope.scale_factor)
            ) ** 2

    @jaxtyped(typechecker=beartype)
    def project_q_resid(
        self,
        x: Float[Tensor, "t {self.config.dim}"],
    ) -> Float[Tensor, "t {self.config.q_lora_rank}"]:
        return self.q_a_layernorm(self.q_a_proj(x))

    @jaxtyped(typechecker=beartype)
    def _project_query(
        self,
        x: Float[Tensor, "t {self.config.dim}"],
        q_resid: Float[Tensor, "t {self.config.q_lora_rank}"] | None = None,
    ) -> tuple[
        Float[Tensor, "t {self.config.n_heads} {self.config.qk_nope_head_dim}"],
        Float[Tensor, "t {self.config.n_heads} {self.config.qk_rope_head_dim}"],
    ]:
        if q_resid is None:
            q_resid = self.project_q_resid(x)

        q_states = self.q_b_proj(q_resid)
        q_states = q_states.reshape(
            q_states.shape[0],
            self.config.n_heads,
            self.config.qk_head_dim,
        )

        q_pass, q_rope = torch.split(
            q_states,
            [self.config.qk_nope_head_dim, self.config.qk_rope_head_dim],
            dim=-1,
        )

        return q_pass, q_rope

    @jaxtyped(typechecker=beartype)
    def _project_kv_latent(
        self,
        x: Float[Tensor, "t {self.config.dim}"],
    ) -> tuple[
        Float[Tensor, "t {self.config.kv_lora_rank}"],
        Float[Tensor, "t 1 {self.config.qk_rope_head_dim}"],
    ]:
        compressed_kv = self.kv_a_proj_with_mqa(x)

        kv_latent, k_rope = torch.split(
            compressed_kv,
            [self.config.kv_lora_rank, self.config.qk_rope_head_dim],
            dim=-1,
        )

        kv_latent = self.kv_a_layernorm(kv_latent)
        k_rope = k_rope.unsqueeze(-2)

        return kv_latent, k_rope

    @jaxtyped(typechecker=beartype)
    def expand_kv(
        self,
        kv_latent: Float[Tensor, "t {self.config.kv_lora_rank}"],
        k_rope: Float[Tensor, "t 1 {self.config.qk_rope_head_dim}"],
    ) -> tuple[
        Float[Tensor, "t {self.config.n_kv_heads} {self.config.qk_head_dim}"],
        Float[Tensor, "t {self.config.n_kv_heads} {self.config.v_head_dim}"],
    ]:
        kv_states = self.kv_b_proj(kv_latent)

        kv_states = kv_states.reshape(
            kv_states.shape[0],
            self.config.n_kv_heads,
            self.config.qk_nope_head_dim + self.config.v_head_dim,
        )

        k_pass, value_states = torch.split(
            kv_states,
            [self.config.qk_nope_head_dim, self.config.v_head_dim],
            dim=-1,
        )

        k_rope = k_rope.expand(-1, self.config.n_kv_heads, -1)

        key_states = torch.cat([k_pass, k_rope], dim=-1)

        return key_states, value_states

    @jaxtyped(typechecker=beartype)
    def project_latent(
        self,
        x: Float[Tensor, "t {self.config.dim}"],
        /,
        *,
        position_indices: Tensor,
        max_position_idx: int,
        q_resid: Float[Tensor, "t {self.config.q_lora_rank}"] | None = None,
        sequence_data: SequenceData | None = None,
        state_cache: MLACache | None = None,
    ) -> tuple[
        Float[Tensor, "t {self.config.n_heads} {self.config.qk_nope_head_dim}"],
        Float[Tensor, "t {self.config.n_heads} {self.config.qk_rope_head_dim}"],
        Float[Tensor, "kv_t {self.config.kv_lora_rank}"],
        Float[Tensor, "kv_t 1 {self.config.qk_rope_head_dim}"],
    ]:
        if state_cache is not None and sequence_data is None:
            raise ValueError("MLA caching requires sequence_data")
        if self.config.query_scaling_beta and position_indices.ndim != 1:
            raise ValueError("MLA query scaling requires one position per token")

        q_pass, q_rot = self._project_query(x, q_resid=q_resid)
        kv_latent, k_rot = self._project_kv_latent(x)

        q_rot, k_rot = self.rope(
            q_rot,
            k_rot,
            position_indices=position_indices,
            max_position_idx=max_position_idx,
        )

        # Scale both components before they enter either expanded attention or
        # latent decode, so the two execution paths have identical logits.
        if self.attention_scale != 1.0 or self.config.query_scaling_beta:
            scale = (
                1
                + self.config.query_scaling_beta
                * torch.log1p(
                    torch.div(
                        position_indices,
                        self.config.original_max_position_embeddings,
                        rounding_mode="floor",
                    ).float()
                )
            ) * self.attention_scale
            scale = scale[:, None, None].to(q_pass.dtype)
            q_pass = q_pass * scale
            q_rot = q_rot * scale

        if state_cache is not None:
            assert sequence_data is not None
            kv_latent, k_rot = state_cache.update(
                kv_latent,
                k_rot,
                sequence_data,
            )

        return q_pass, q_rot, kv_latent, k_rot

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        x: Float[Tensor, "t {self.config.dim}"],
        /,
        *,
        position_indices: Tensor,
        max_position_idx: int,
        q_resid: Float[Tensor, "t {self.config.q_lora_rank}"] | None = None,
        sequence_data: SequenceData | None = None,
        state_cache: MLACache | None = None,
    ) -> tuple[
        Float[Tensor, "t {self.config.n_heads} {self.config.qk_head_dim}"],
        Float[Tensor, "kv_t {self.config.n_kv_heads} {self.config.qk_head_dim}"],
        Float[Tensor, "kv_t {self.config.n_kv_heads} {self.config.v_head_dim}"],
    ]:
        q_pass, q_rot, kv_latent, k_rot = self.project_latent(
            x,
            position_indices=position_indices,
            max_position_idx=max_position_idx,
            q_resid=q_resid,
            sequence_data=sequence_data,
            state_cache=state_cache,
        )

        query_states = torch.cat([q_pass, q_rot], dim=-1)
        key_states, value_states = self.expand_kv(kv_latent, k_rot)

        return query_states, key_states, value_states

    @jaxtyped(typechecker=beartype)
    def optimized_decode(
        self,
        q_pass: Float[Tensor, "t {self.config.n_heads} {self.config.qk_nope_head_dim}"],
        q_rot: Float[Tensor, "t {self.config.n_heads} {self.config.qk_rope_head_dim}"],
        kv_latent: Float[Tensor, "kv_t {self.config.kv_lora_rank}"],
        k_rot: Float[Tensor, "kv_t 1 {self.config.qk_rope_head_dim}"],
        *,
        query_sequence_data: SequenceData,
        kv_sequence_data: SequenceData,
        causal: bool,
        softmax_scale: float | None = None,
    ) -> Float[Tensor, "t {self.config.n_heads} {self.config.v_head_dim}"]:
        config = self.config
        groups = config.n_kv_heads
        repeats = config.n_heads // groups

        weight = self.kv_b_proj.weight.reshape(
            groups,
            config.qk_nope_head_dim + config.v_head_dim,
            config.kv_lora_rank,
        )

        w_k, w_v = torch.split(
            weight,
            [config.qk_nope_head_dim, config.v_head_dim],
            dim=1,
        )

        q_pass_grouped = q_pass.reshape(
            q_pass.size(0), groups, repeats, config.qk_nope_head_dim
        )

        q_latent = torch.einsum("tgrp,gpl->tgrl", q_pass_grouped, w_k)
        q_rot_grouped = q_rot.reshape(
            q_rot.size(0), groups, repeats, config.qk_rope_head_dim
        )

        q_lengths = query_sequence_data.lengths_cpu.tolist()
        kv_lengths = kv_sequence_data.lengths_cpu.tolist()
        scale = config.qk_head_dim**-0.5 if softmax_scale is None else softmax_scale
        outputs: list[Tensor] = []

        for query_latent, query_rot, latent, key_rot in zip(
            torch.split(q_latent, q_lengths, dim=0),
            torch.split(q_rot_grouped, q_lengths, dim=0),
            torch.split(kv_latent, kv_lengths, dim=0),
            torch.split(k_rot.squeeze(1), kv_lengths, dim=0),
            strict=True,
        ):
            q_len = query_latent.size(0)
            kv_len = latent.size(0)

            if kv_len < q_len:
                raise ValueError("MLA decode requires kv_len >= q_len")

            content_scores = torch.einsum("tgrl,kl->tgrk", query_latent, latent)

            rope_scores = torch.einsum("tgrd,kd->tgrk", query_rot, key_rot)

            scores = (content_scores.float() + rope_scores.float()) * scale

            if causal:
                q_positions = torch.arange(q_len, device=scores.device)
                kv_positions = torch.arange(kv_len, device=scores.device)

                allowed = kv_positions[None, :] <= (
                    q_positions[:, None] + kv_len - q_len
                )

                scores = scores.masked_fill(
                    ~allowed[:, None, None, :],
                    float("-inf"),
                )

            probs = scores.softmax(dim=-1).to(latent.dtype)

            latent_output = torch.einsum("tgrk,kl->tgrl", probs, latent)

            value_output = torch.einsum("tgrl,gvl->tgrv", latent_output, w_v)

            outputs.append(
                value_output.reshape(q_len, config.n_heads, config.v_head_dim)
            )

        return torch.cat(outputs, dim=0).contiguous()
