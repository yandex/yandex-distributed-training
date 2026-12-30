"""ViT-specific wrappers for overriding HuggingFace state dict conversion to match ViT naming conventions."""

from collections.abc import Iterable
from typing import Any, Generic, Self, TypeVar

import attrs
import torch
import tyro

from ydt_core.adapters import get_named_parameters
from ydt_core.conversion import (
    Combine,
    Conversion,
    HFConversionContext,
    HFConversionMixin,
)
from ydt_core.hf_format import HFFormat
from ydt_core.nn.modules.attention.gqa import (
    GroupedQueryAttention,
    GroupedQueryAttentionConfig,
    GroupedQueryAttentionConfigBase,
    query_projections,
)
from ydt_core.nn.modules.block import (
    DenseTransformerBlock,
    DenseTransformerBlockConfigBase,
    fill_attention_defaults,
    fill_dense_feed_forward_defaults,
    fill_norm_defaults,
)
from ydt_core.nn.modules.mlp import MLP, MLPConfigBase, MLPConfigRegistry
from ydt_core.nn.modules.norm import NormConfigRegistry

ViTTransformerBlockModuleT_co = TypeVar(
    "ViTTransformerBlockModuleT_co", bound="ViTTransformerBlock", covariant=True
)


@attrs.define(slots=False)
class ViTTransformerBlockConfigBase(
    DenseTransformerBlockConfigBase[ViTTransformerBlockModuleT_co],
    Generic[ViTTransformerBlockModuleT_co],  # noqa: UP046
):
    attention: GroupedQueryAttentionConfigBase[GroupedQueryAttention] = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_attention_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    feed_forward: MLPConfigBase[MLP] = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_dense_feed_forward_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


@attrs.define(slots=False)
class ViTTransformerBlockConfig(ViTTransformerBlockConfigBase["ViTTransformerBlock"]):
    pre_attn_norm: NormConfigRegistry | None = attrs.field(
        default=tyro.constructors.MISSING_NONPROP,
        converter=attrs.converters.optional(
            attrs.Converter(fill_norm_defaults, takes_self=True)  # type: ignore[misc, call-overload]
        ),
    )
    attention: GroupedQueryAttentionConfig = attrs.field(
        default=tyro.constructors.MISSING_NONPROP,
        converter=attrs.Converter(fill_attention_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    pre_ffn_norm: NormConfigRegistry | None = attrs.field(
        default=tyro.constructors.MISSING_NONPROP,
        converter=attrs.converters.optional(
            attrs.Converter(fill_norm_defaults, takes_self=True)  # type: ignore[misc, call-overload]
        ),
    )
    feed_forward: MLPConfigRegistry = attrs.field(
        default=tyro.constructors.MISSING_NONPROP,
        converter=attrs.Converter(fill_dense_feed_forward_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def build_module(
        self,
        *,
        block_index: int | None = None,
        engram_index: int | None = None,
    ) -> "ViTTransformerBlock":
        return ViTTransformerBlock(
            self,
            block_index=block_index,
            engram_index=engram_index,
        )


class ViTTransformerBlock(DenseTransformerBlock):
    config: ViTTransformerBlockConfigBase[Self]

    def __init__(
        self,
        config: ViTTransformerBlockConfigBase[Self],
        *,
        block_index: int | None = None,
        engram_index: int | None = None,
    ):
        super().__init__(
            config=config,
            block_index=block_index,
            engram_index=engram_index,
        )

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {
            **(
                {
                    f"pre_attn_norm.{fqn.removeprefix('layer_norm1.')}": tensor
                    for fqn, tensor in state_dict.items()
                    if fqn.startswith("layer_norm1.")
                }
                if self.config.pre_attn_norm is not None
                else {}
            ),
            **{
                f"attention.{fqn}": tensor
                for fqn, tensor in self.attention.convert_state_dict_from_hf(
                    {
                        (
                            fqn.removeprefix("self_attn.")
                            if not fqn.startswith("self_attn.out_proj")
                            else f"o_proj.{fqn.removeprefix('self_attn.out_proj.')}"
                        ): tensor
                        for fqn, tensor in state_dict.items()
                        if fqn.startswith("self_attn.")
                    },
                    hf_format=hf_format,
                ).items()
            },
            **(
                {
                    f"pre_ffn_norm.{fqn.removeprefix('layer_norm2.')}": tensor
                    for fqn, tensor in state_dict.items()
                    if fqn.startswith("layer_norm2.")
                }
                if self.config.pre_ffn_norm is not None
                else {}
            ),
            **{
                f"feed_forward.{fqn}": tensor
                for fqn, tensor in self.feed_forward.convert_state_dict_from_hf(
                    {
                        fqn.removeprefix("mlp."): tensor
                        for fqn, tensor in state_dict.items()
                        if fqn.startswith("mlp.")
                    },
                    hf_format=hf_format,
                ).items()
            },
        }

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {
            **(
                {
                    f"layer_norm1.{fqn.removeprefix('pre_attn_norm.')}": tensor
                    for fqn, tensor in state_dict.items()
                    if fqn.startswith("pre_attn_norm.")
                }
                if self.config.pre_attn_norm is not None
                else {}
            ),
            **{
                (
                    f"self_attn.{fqn}"
                    if not fqn.startswith("o_proj")
                    else f"self_attn.out_proj.{fqn.removeprefix('o_proj.')}"
                ): tensor
                for fqn, tensor in self.attention.convert_state_dict_to_hf(
                    {
                        fqn.removeprefix("attention."): tensor
                        for fqn, tensor in state_dict.items()
                        if fqn.startswith("attention.")
                    },
                    hf_format=hf_format,
                ).items()
            },
            **(
                {
                    f"layer_norm2.{fqn.removeprefix('pre_ffn_norm.')}": tensor
                    for fqn, tensor in state_dict.items()
                    if fqn.startswith("pre_ffn_norm.")
                }
                if self.config.pre_ffn_norm is not None
                else {}
            ),
            **{
                f"mlp.{fqn}": tensor
                for fqn, tensor in self.feed_forward.convert_state_dict_to_hf(
                    {
                        fqn.removeprefix("feed_forward."): tensor
                        for fqn, tensor in state_dict.items()
                        if fqn.startswith("feed_forward.")
                    },
                    hf_format=hf_format,
                ).items()
            },
        }

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> Iterable[str]:
        return (
            *(
                f"layer_norm1.{fqn}"
                for fqn, _ in get_named_parameters(self.pre_attn_norm)
            ),
            *(
                (
                    f"self_attn.{fqn}"
                    if not fqn.startswith("o_proj")
                    else f"self_attn.out_proj.{fqn.removeprefix('o_proj.')}"
                )
                for fqn in self.attention.hf_fqns(hf_format=hf_format)
            ),
            *(
                f"layer_norm2.{fqn}"
                for fqn, _ in get_named_parameters(self.pre_ffn_norm)
            ),
            *(f"mlp.{fqn}" for fqn in self.feed_forward.hf_fqns(hf_format=hf_format)),
        )

    def hf_fqn_to_shard_dim_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        return {
            **{
                f"layer_norm1.{fqn}": 0
                for fqn, _ in get_named_parameters(self.pre_attn_norm)
            },
            **{
                (
                    f"self_attn.{fqn}"
                    if not fqn.startswith("o_proj")
                    else f"self_attn.out_proj.{fqn.removeprefix('o_proj.')}"
                ): dim
                for fqn, dim in self.attention.hf_fqn_to_shard_dim_mapping(
                    hf_format=hf_format
                ).items()
            },
            **{
                f"layer_norm2.{fqn}": 0
                for fqn, _ in get_named_parameters(self.pre_ffn_norm)
            },
            **{
                f"mlp.{fqn}": dim
                for fqn, dim in self.feed_forward.hf_fqn_to_shard_dim_mapping(
                    hf_format=hf_format
                ).items()
            },
        }


@attrs.define(slots=False)
class Qwen35ViTTransformerBlockConfig(
    ViTTransformerBlockConfigBase["Qwen35ViTTransformerBlock"]
):
    pre_attn_norm: NormConfigRegistry | None = attrs.field(
        kw_only=True,
        converter=attrs.converters.optional(
            attrs.Converter(fill_norm_defaults, takes_self=True)  # type: ignore[misc, call-overload]
        ),
    )
    attention: GroupedQueryAttentionConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_attention_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    pre_ffn_norm: NormConfigRegistry | None = attrs.field(
        kw_only=True,
        converter=attrs.converters.optional(
            attrs.Converter(fill_norm_defaults, takes_self=True)  # type: ignore[misc, call-overload]
        ),
    )
    feed_forward: MLPConfigRegistry = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_dense_feed_forward_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def build_module(
        self,
        *,
        block_index: int | None = None,
        engram_index: int | None = None,
    ) -> "Qwen35ViTTransformerBlock":
        return Qwen35ViTTransformerBlock(
            self,
            block_index=block_index,
            engram_index=engram_index,
        )


class Qwen35ViTTransformerBlock(HFConversionMixin, ViTTransformerBlock):
    def hf_conversion(self, ctx: HFConversionContext) -> Conversion:
        attn = ctx.child_ctx("attention", "attn")
        config = self.config.attention
        q_rows = config.n_heads * config.head_dim * (2 if config.gated else 1)
        kv_rows = config.n_kv_heads * config.head_dim
        return Combine(
            ctx.module(self.pre_attn_norm, "pre_attn_norm", "norm1")
            if self.config.pre_attn_norm is not None
            else Combine(),
            query_projections(
                self.attention,
                attn,
                self.config.attention.gated,
                self.config.attention.n_heads,
                qkv_name="qkv",
                qkv_sizes=(q_rows, kv_rows, kv_rows),
                output_name="proj",
            ),
            attn.module(self.attention.sdpa_impl, "sdpa_impl", "")
            if isinstance(self.attention.sdpa_impl, torch.nn.Module)
            else Combine(),
            ctx.module(self.pre_ffn_norm, "pre_ffn_norm", "norm2")
            if self.config.pre_ffn_norm is not None
            else Combine(),
            self.feed_forward.hf_conversion(
                ctx.child_ctx("feed_forward", "mlp"),
                names={"fc1": "linear_fc1", "fc2": "linear_fc2"},
            ),
        )
