from __future__ import annotations

from dataclasses import dataclass
from functools import singledispatch
from typing import TYPE_CHECKING, Any, Protocol, Self

from ydt_core.nn.models import ModelBase
from ydt_core.nn.models.mtp import LanguageModelWithMTPConfig
from ydt_core.nn.models.mtp.qwen38 import Qwen38LMWithMTPConfig, Qwen38MTPHeadConfig
from ydt_core.nn.models.qwen3 import Qwen3LanguageModelConfig
from ydt_core.nn.models.qwen3_moe import Qwen3MoELanguageModelConfig
from ydt_core.nn.models.qwen35 import Qwen35LanguageModelConfig
from ydt_core.nn.models.qwen35_moe import Qwen35MoELanguageModelConfig
from ydt_core.nn.models.qwen38 import Qwen38QSALanguageModelConfig
from ydt_core.nn.models.vlm.mtp import VLMWithMTPConfig
from ydt_core.nn.models.vlm.mtp.qwen38 import Qwen38VLMWithMTPConfig
from ydt_core.nn.models.vlm.qwen35_moe import Qwen35MoEVLMConfig
from ydt_core.nn.models.vlm.qwen38 import Qwen38VLMConfig
from ydt_core.nn.modules.mtp import MTPHeadConfig

if TYPE_CHECKING:
    from collections.abc import Callable

    from ydt_core.nn.models.language_model import LanguageModelOptimizationsConfig

    from ydt_rl.batch.builders import LMBatchBuilder


class PolicyModelConfig(Protocol):
    def build_module(self) -> PolicyModel: ...


class HFConvertibleModelConfig(PolicyModelConfig, Protocol):
    @classmethod
    def from_hf_config(cls, hf_config: Any) -> Self: ...


# FIXME(YDTCORE-345): Make the HF conversion and loss_fn requirements explicit.
type PolicyModel = ModelBase[Any, Any, Any]


@dataclass(frozen=True)
class PolicyAdapter:
    prepare: Callable[[PolicyModel], LMBatchBuilder]
    validate: Callable[[LanguageModelOptimizationsConfig, str], None]
    preserve_tied_embeddings: bool = False


POLICY_ADAPTERS: dict[type[HFConvertibleModelConfig], PolicyAdapter] = {}


def register_policy_model(
    model_type: str, config: type[HFConvertibleModelConfig], adapter: PolicyAdapter
) -> None:
    key = model_type.lower()
    if (
        key in LANGUAGE_MODEL_CONFIGS
        or config in LANGUAGE_MODEL_CONFIGS.values()
        or config in VLM_MODEL_CONFIGS.values()
    ):
        raise ValueError(f"Policy model already registered: {model_type}")
    LANGUAGE_MODEL_CONFIGS[key] = config
    POLICY_ADAPTERS[config] = adapter


LANGUAGE_MODEL_CONFIGS: dict[str, type[HFConvertibleModelConfig]] = {
    "qwen3": Qwen3LanguageModelConfig,
    "qwen3_moe": Qwen3MoELanguageModelConfig,
    "qwen3_5": Qwen35LanguageModelConfig,
    "qwen3_5_text": Qwen35LanguageModelConfig,
    "qwen3_5_moe": Qwen35MoELanguageModelConfig,
    "qwen3_5_moe_text": Qwen35MoELanguageModelConfig,
    # Qwen3.8-Flash-Next text-only checkpoints; the "qwen4_exp" multimodal wrapper is a VLM below.
    "qwen4_exp_text": Qwen38QSALanguageModelConfig,
}

VLM_MODEL_CONFIGS: dict[str, type[HFConvertibleModelConfig]] = {
    "qwen3_5_moe": Qwen35MoEVLMConfig,
    "qwen4_exp": Qwen38VLMConfig,
}

VLM_CONFIG_TYPES = (Qwen35MoEVLMConfig, Qwen38VLMConfig)

MOE_CONFIG_TYPES = (
    Qwen3MoELanguageModelConfig,
    Qwen35MoELanguageModelConfig,
    Qwen35MoEVLMConfig,
    Qwen38QSALanguageModelConfig,
    Qwen38VLMConfig,
)


@singledispatch
def build_mtp_config(base: HFConvertibleModelConfig, *, stop_grad_base_model: bool) -> PolicyModelConfig:
    raise ValueError(f"MTP is not supported for {type(base).__name__}")


@build_mtp_config.register
def _qwen35_lm_mtp(
    base: Qwen35MoELanguageModelConfig, *, stop_grad_base_model: bool
) -> LanguageModelWithMTPConfig:
    return LanguageModelWithMTPConfig(
        base=base,
        mtp=MTPHeadConfig(stop_grad_base_model=stop_grad_base_model),
        transformer_output_after_norm=False,
    )


@build_mtp_config.register
def _qwen35_vlm_mtp(base: Qwen35MoEVLMConfig, *, stop_grad_base_model: bool) -> VLMWithMTPConfig:
    return VLMWithMTPConfig(
        base=base,
        mtp=MTPHeadConfig(stop_grad_base_model=stop_grad_base_model),
        transformer_output_after_norm=False,
    )


@build_mtp_config.register
def _qwen38_lm_mtp(
    base: Qwen38QSALanguageModelConfig, *, stop_grad_base_model: bool
) -> Qwen38LMWithMTPConfig:
    return Qwen38LMWithMTPConfig(
        base=base,
        mtp=Qwen38MTPHeadConfig(stop_grad_base_model=stop_grad_base_model),
    )


@build_mtp_config.register
def _qwen38_vlm_mtp(base: Qwen38VLMConfig, *, stop_grad_base_model: bool) -> Qwen38VLMWithMTPConfig:
    return Qwen38VLMWithMTPConfig(
        base=base,
        mtp=Qwen38MTPHeadConfig(stop_grad_base_model=stop_grad_base_model),
    )


def supports_mtp(model_config_cls: type[HFConvertibleModelConfig]) -> bool:
    return build_mtp_config.dispatch(model_config_cls) is not build_mtp_config.dispatch(object)


def get_model_config_cls(
    model_type: str,
    *,
    has_vision_config: bool,
) -> type[HFConvertibleModelConfig]:
    model_configs = VLM_MODEL_CONFIGS if has_vision_config else LANGUAGE_MODEL_CONFIGS
    try:
        return model_configs[model_type.lower()]
    except KeyError as error:
        supported = ", ".join(sorted(model_configs))
        raise ValueError(
            f"Unsupported model_type: {model_type}. Supported model types: {supported}"
        ) from error
