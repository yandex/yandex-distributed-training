from typing import Any

from transformers.models.qwen3_5.configuration_qwen3_5 import (
    Qwen3_5VisionConfig as HFQwen3_5VisionConfig,
)
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
    Qwen3_5MoeVisionConfig,
)

from ydt_core.nn.modules.attention.gqa import GroupedQueryAttentionConfig
from ydt_core.nn.modules.mlp import GELUTanhConfig
from ydt_core.nn.modules.norm import LayerNormConfig
from ydt_core.nn.modules.rope import VisionRotaryConfig

from .adapter import PatchMergerConfig
from .block import Qwen35ViTTransformerBlockConfig
from .configs import Qwen35VisionTransformerConfig
from .embeddings import Qwen35VisionEmbeddingsConfig
from .positional_encoding import LearnablePositionalEncodingConfig

QWEN35_SUPPORTED_TEMPORAL_PATCH_SIZE = 2


def vision_from_hf(
    vision_config: HFQwen3_5VisionConfig | Qwen3_5MoeVisionConfig,
) -> tuple[Qwen35VisionTransformerConfig, PatchMergerConfig]:
    if not isinstance(vision_config.patch_size, int):
        raise ValueError("Qwen3.5 YDT VLM requires an integer patch_size")
    if vision_config.hidden_act != "gelu_pytorch_tanh":
        raise ValueError(
            "Qwen3.5 VLM only supports vision hidden_act='gelu_pytorch_tanh'"
        )
    if vision_config.temporal_patch_size != QWEN35_SUPPORTED_TEMPORAL_PATCH_SIZE:
        raise ValueError(
            "Qwen3.5 YDT image embeddings only support "
            f"temporal_patch_size={QWEN35_SUPPORTED_TEMPORAL_PATCH_SIZE}"
        )
    if getattr(vision_config, "deepstack_visual_indexes", []):
        raise ValueError("Qwen3.5 YDT VLM does not support deepstack")

    hidden_size = vision_config.hidden_size
    num_heads = vision_config.num_heads
    head_dim = hidden_size // num_heads
    return (
        Qwen35VisionTransformerConfig(
            dim=hidden_size,
            n_layers=vision_config.depth,
            vision_embeddings=Qwen35VisionEmbeddingsConfig(
                num_positions=vision_config.num_position_embeddings,
                patch_size=vision_config.patch_size,
                num_channels=vision_config.in_channels,
                patch_embedding_bias=True,
                positional_encoding=LearnablePositionalEncodingConfig(),
            ),
            block=Qwen35ViTTransformerBlockConfig(
                pre_attn_norm=LayerNormConfig(eps=1e-6),
                attention=GroupedQueryAttentionConfig(
                    n_heads=num_heads,
                    n_kv_heads=num_heads,
                    head_dim=head_dim,
                    causal=False,
                    rope=VisionRotaryConfig(dim=head_dim // 2),
                ),
                pre_ffn_norm=LayerNormConfig(eps=1e-6),
                feed_forward=GELUTanhConfig(hidden_dim=vision_config.intermediate_size),
            ),
        ),
        PatchMergerConfig(
            hidden_size=hidden_size,
            output_hidden_size=vision_config.out_hidden_size,
            spatial_merge_size=vision_config.spatial_merge_size,
        ),
    )


def vision_to_hf(
    vision: Qwen35VisionTransformerConfig, adapter: PatchMergerConfig
) -> dict[str, Any]:
    embeddings = vision.vision_embeddings
    attention = vision.block.attention
    feed_forward = vision.block.feed_forward
    return {
        "depth": vision.n_layers,
        "hidden_size": vision.dim,
        "hidden_act": "gelu_pytorch_tanh",
        "intermediate_size": feed_forward.hidden_dim,
        "num_heads": attention.n_heads,
        "in_channels": embeddings.num_channels,
        "patch_size": embeddings.patch_size,
        "spatial_merge_size": adapter.spatial_merge_size,
        "temporal_patch_size": QWEN35_SUPPORTED_TEMPORAL_PATCH_SIZE,
        "out_hidden_size": adapter.output_hidden_size,
        "num_position_embeddings": embeddings.num_positions,
    }
