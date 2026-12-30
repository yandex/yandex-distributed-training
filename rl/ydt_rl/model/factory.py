from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from transformers import AutoConfig
from ydt_core.nn.models.qwen35_moe import Qwen35MoELanguageModelConfig
from ydt_core.nn.models.qwen38 import Qwen38QSALanguageModelConfig
from ydt_core.nn.models.vlm.base import VLMConfig
from ydt_core.nn.models.vlm.qwen35_moe import Qwen35MoEVLMConfig
from ydt_core.nn.models.vlm.qwen38 import Qwen38VLMConfig

from ydt_rl.batch.builders import (
    LanguageModelBatchBuilder,
    LMBatchBuilder,
    Qwen35MoEVLMBatchBuilder,
    Qwen38MoEVLMBatchBuilder,
)

from .registry import (
    LANGUAGE_MODEL_CONFIGS,
    MOE_CONFIG_TYPES,
    POLICY_ADAPTERS,
    PolicyModel,
    PolicyModelConfig,
    build_mtp_config,
    get_model_config_cls,
)

# FIXME: Derive batching requirements from native position encoding instead of
# maintaining a model list here. MoE membership does not determine position encoding.
_MROPE_TEXT_CONFIG_TYPES = (Qwen35MoELanguageModelConfig, Qwen38QSALanguageModelConfig)

if TYPE_CHECKING:
    from pathlib import Path

    from ydt_core.distributed.parallel_dims import ParallelDims
    from ydt_core.nn.models.language_model import LanguageModelOptimizationsConfig

    from ydt_rl.config import ActorMTPConfig
    from ydt_rl.topology import Topology


def _convert_tied_embeddings_config_to_untied(hf_config: Any) -> bool:
    text_config = getattr(hf_config, "text_config", None)
    source_has_tied_embeddings = bool(
        getattr(hf_config, "tie_word_embeddings", False)
        or (text_config is not None and getattr(text_config, "tie_word_embeddings", False))
    )
    if not source_has_tied_embeddings:
        return False

    hf_config.tie_word_embeddings = False
    if text_config is not None:
        text_config.tie_word_embeddings = False
    return True


def load_ydt_compatible_hf_config(local_path: str | Path) -> tuple[Any, bool]:
    hf_config = AutoConfig.from_pretrained(
        str(local_path),
        trust_remote_code=False,
    )
    config_cls = LANGUAGE_MODEL_CONFIGS.get(str(getattr(hf_config, "model_type", "")).lower())
    adapter = POLICY_ADAPTERS.get(config_cls) if config_cls else None
    if adapter is not None and adapter.preserve_tied_embeddings:
        return hf_config, False
    source_has_tied_embeddings = _convert_tied_embeddings_config_to_untied(hf_config)
    return hf_config, source_has_tied_embeddings


@dataclass(frozen=True)
class DistributedPolicyModel:
    model: PolicyModel
    source_has_tied_embeddings: bool
    parallel_dims: ParallelDims | None
    lm_batch_builder: LMBatchBuilder


def build_distributed_policy_model(
    checkpoint_path: str | Path,
    optimizations: LanguageModelOptimizationsConfig,
    topology: Topology,
    *,
    router_replay: bool = False,
    mtp: ActorMTPConfig | None = None,
) -> DistributedPolicyModel:
    hf_config, source_has_tied_embeddings = load_ydt_compatible_hf_config(checkpoint_path)
    ydt_config_cls = get_model_config_cls(
        str(hf_config.model_type),
        has_vision_config=getattr(hf_config, "vision_config", None) is not None,
    )
    ydt_config = ydt_config_cls.from_hf_config(hf_config)
    if isinstance(ydt_config, MOE_CONFIG_TYPES):
        language_config = ydt_config.language_model if isinstance(ydt_config, VLMConfig) else ydt_config
        language_config.transformer.load_balancing_loss = None
    elif router_replay:
        raise ValueError("R3 requires a supported MoE language model")
    model_config: PolicyModelConfig = ydt_config
    if mtp is not None:
        model_config = build_mtp_config(ydt_config, stop_grad_base_model=mtp.stop_grad_base_model)
    with torch.device("meta"):
        model = model_config.build_module()
    parallelism = optimizations.parallelism
    parallel_dims = (
        parallelism.build_parallel_dims(local_world_size=topology.local_world_size)
        if parallelism is not None
        else None
    )
    # Shard meta parameters before materialization, but initialize the FSDP
    # runtime only after the HF weights have been loaded.
    optimizations.apply(model, parallel_dims=parallel_dims, skip_init=True)
    model.to_empty(device=topology.device)
    builder: LMBatchBuilder
    if adapter := POLICY_ADAPTERS.get(ydt_config_cls):
        builder = adapter.prepare(model)
    elif isinstance(ydt_config, Qwen38VLMConfig):
        builder = Qwen38MoEVLMBatchBuilder(ydt_config, router_replay=router_replay)
    elif isinstance(ydt_config, Qwen35MoEVLMConfig):
        builder = Qwen35MoEVLMBatchBuilder(ydt_config, router_replay=router_replay)
    else:
        builder = LanguageModelBatchBuilder(
            is_mrope=isinstance(ydt_config, _MROPE_TEXT_CONFIG_TYPES),
            router_replay=router_replay,
        )
    return DistributedPolicyModel(
        model=model,
        source_has_tied_embeddings=source_has_tied_embeddings,
        parallel_dims=parallel_dims,
        lm_batch_builder=builder,
    )


__all__ = [
    "DistributedPolicyModel",
    "build_distributed_policy_model",
    "load_ydt_compatible_hf_config",
]
