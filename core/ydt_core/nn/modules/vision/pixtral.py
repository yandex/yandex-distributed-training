import math
from collections.abc import Iterable
from typing import Any, ClassVar

import attrs
import torch

from ydt_core.hf_format import HFFormat
from ydt_core.nn.modules.attention.gqa import GroupedQueryAttentionConfig
from ydt_core.nn.modules.attention.mask import DocumentAttentionMaskConfig
from ydt_core.nn.modules.mlp import GatedLinearUnitConfig, SwiGLUConfig
from ydt_core.nn.modules.norm import RMSNormConfig
from ydt_core.nn.modules.residual.standard import StandardResidualConfig
from ydt_core.nn.modules.rope import PixtralRotaryConfig
from ydt_core.nn.modules.transformer import fill_dense_block_defaults

from .block import ViTTransformerBlockConfig
from .embeddings import VisionEmbeddings, VisionEmbeddingsConfig
from .transformer import (
    VisionTransformer,
    VisionTransformerConfigBase,
    fill_vision_embeddings_defaults,
)

PIXTRAL_NORM_EPS = 1e-5


@attrs.define(slots=False)
class PixtralVisionEmbeddingsConfig(VisionEmbeddingsConfig):
    def build_module(self) -> "PixtralVisionEmbeddings":
        return PixtralVisionEmbeddings(self)


class PixtralVisionEmbeddings(VisionEmbeddings):
    def __init__(self, config: PixtralVisionEmbeddingsConfig):
        if config.patch_embedding_bias or config.positional_encoding is not None:
            raise ValueError(
                "Pixtral requires unbiased patch convolution without learned positions"
            )
        super().__init__(config)
        self.norm = RMSNormConfig(dim=config.hidden_size, eps=1e-5).build_module()

    def init_weights(self) -> None:
        super().init_weights()
        self.norm.init_weights()

    def forward(
        self,
        pixel_values: torch.Tensor,
        patch_image_sizes: torch.Tensor,
        position_indices: torch.Tensor,
    ) -> torch.Tensor:
        return self.norm(
            super().forward(pixel_values, patch_image_sizes, position_indices)
        )

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {
            key: value
            for key, value in state_dict.items()
            if key in self.hf_fqns(hf_format=hf_format)
        }

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return self.convert_state_dict_from_hf(state_dict, hf_format=hf_format)

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> Iterable[str]:
        return ("patch_embedding.weight", "norm.weight")


@attrs.define(slots=False)
class PixtralVisionTransformerConfig(
    VisionTransformerConfigBase["PixtralVisionTransformer"]
):
    type: ClassVar[str] = "Pixtral"
    dim: int = 1024
    n_layers: int = 24
    bias: bool = False
    vision_embeddings: PixtralVisionEmbeddingsConfig = attrs.field(
        factory=lambda: PixtralVisionEmbeddingsConfig(
            patch_size=14, num_positions=12100
        ),
        converter=attrs.Converter(fill_vision_embeddings_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    block: ViTTransformerBlockConfig = attrs.field(
        factory=lambda: ViTTransformerBlockConfig(
            pre_attn_norm=RMSNormConfig(eps=1e-5),
            attention=GroupedQueryAttentionConfig(
                n_heads=16,
                n_kv_heads=16,
                head_dim=64,
                causal=False,
                rope=PixtralRotaryConfig(),
            ),
            pre_ffn_norm=RMSNormConfig(eps=1e-5),
            feed_forward=SwiGLUConfig(hidden_dim=4096),
        ),
        converter=attrs.Converter(fill_dense_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def build_module(self) -> "PixtralVisionTransformer":
        self.validate_hf_compatibility()
        return PixtralVisionTransformer(self)

    def validate_hf_compatibility(self) -> None:
        attention = self.block.attention
        if (
            attention.causal
            or attention.bias
            or attention.output_bias
            or attention.gated
            or attention.mla is not None
            or attention.qk_norm is not None
            or attention.sliding_window is not None
            or attention.learnable_sinks
            or attention.n_heads != attention.n_kv_heads
            or attention.n_heads * attention.head_dim != self.dim
            or (attention.dim, attention.kv_dim, attention.out_dim)
            != (self.dim, self.dim, self.dim)
            or not isinstance(
                attention.attention_mask_config, DocumentAttentionMaskConfig
            )
        ):
            raise ValueError(
                "Pixtral requires unbiased bidirectional full-head attention"
            )
        rope = attention.rope
        if (
            not isinstance(rope, PixtralRotaryConfig)
            or rope.dim != attention.head_dim
            or rope.interleaved
            or rope.partial_rotary_factor != 1.0
        ):
            raise ValueError(
                "Pixtral requires full non-interleaved axial rotary embeddings"
            )
        for norm in (self.block.pre_attn_norm, self.block.pre_ffn_norm):
            if (
                not isinstance(norm, RMSNormConfig)
                or norm.eps != PIXTRAL_NORM_EPS
                or norm.zero_centered
                or norm.dim != self.dim
            ):
                raise ValueError("Pixtral requires RMSNorm with eps=1e-5")
        ffn = self.block.feed_forward
        if (
            not isinstance(ffn, SwiGLUConfig)
            or ffn.glu != GatedLinearUnitConfig(activation_fn="SiLU")
            or ffn.bias
            or ffn.dim != self.dim
            or not isinstance(self.block.residual, StandardResidualConfig)
        ):
            raise ValueError("Pixtral requires unbiased SwiGLU and standard residuals")
        embeddings = self.vision_embeddings
        if (
            embeddings.hidden_size != self.dim
            or embeddings.patch_embedding_bias
            or embeddings.positional_encoding is not None
            or embeddings.num_positions <= 0
            or math.isqrt(embeddings.num_positions) ** 2 != embeddings.num_positions
        ):
            raise ValueError(
                "Pixtral requires unbiased patches and a square position grid"
            )


class PixtralVisionTransformer(VisionTransformer):
    config: PixtralVisionTransformerConfig

    def __init__(self, config: PixtralVisionTransformerConfig):
        super().__init__(config)

    @staticmethod
    def _from_hf_key(key: str) -> str:
        return (
            key.replace("patch_conv.", "embeddings.patch_embedding.")
            .replace("ln_pre.", "embeddings.norm.")
            .replace("transformer.layers.", "encoder.layers.")
            .replace(".attention_norm.", ".layer_norm1.")
            .replace(".ffn_norm.", ".layer_norm2.")
            .replace(".attention.o_proj.", ".self_attn.out_proj.")
            .replace(".attention.", ".self_attn.")
            .replace(".feed_forward.", ".mlp.")
        )

    @staticmethod
    def _to_hf_key(key: str) -> str:
        return (
            key.replace("embeddings.patch_embedding.", "patch_conv.")
            .replace("embeddings.norm.", "ln_pre.")
            .replace("encoder.layers.", "transformer.layers.")
            .replace(".layer_norm1.", ".attention_norm.")
            .replace(".layer_norm2.", ".ffn_norm.")
            .replace(".self_attn.out_proj.", ".attention.o_proj.")
            .replace(".self_attn.", ".attention.")
            .replace(".mlp.", ".feed_forward.")
        )

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, torch.Tensor]:
        return super().convert_state_dict_from_hf(
            {self._from_hf_key(key): value for key, value in state_dict.items()},
            hf_format=hf_format,
        )

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, torch.Tensor]:
        return {
            self._to_hf_key(key): value
            for key, value in super()
            .convert_state_dict_to_hf(state_dict, hf_format=hf_format)
            .items()
        }

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> Iterable[str]:
        return (self._to_hf_key(key) for key in super().hf_fqns(hf_format=hf_format))

    def hf_fqn_to_shard_dim_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        return {
            self._to_hf_key(key): dim
            for key, dim in super()
            .hf_fqn_to_shard_dim_mapping(hf_format=hf_format)
            .items()
        }
