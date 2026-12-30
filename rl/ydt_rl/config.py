import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import cattrs
from cattrs.errors import BaseValidationError
from cattrs.v import format_exception as default_format_exception
from transformers import AutoConfig
from ydt_core.distributed.expert_parallel import AllGatherEPConfig
from ydt_core.distributed.fsdp import FSDP2Config, YaFSDPConfig
from ydt_core.experimental.optim.optimizers2d.muon import MuonConfig
from ydt_core.lr_scheduler import LRSchedulerConfig
from ydt_core.nn.models.language_model import LanguageModelOptimizationsConfig
from ydt_core.optim import OptimizerConfigRegistry, PairedOptimizerConfig
from ydt_core.optim.adamw import AdamWConfig

from .model.registry import (
    MOE_CONFIG_TYPES,
    POLICY_ADAPTERS,
    HFConvertibleModelConfig,
    get_model_config_cls,
    supports_mtp,
)
from .topology import Topology


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class HFModelConfig:
    local_path: Path


@dataclass(frozen=True)
class ActorMTPConfig:
    stop_grad_base_model: bool = False
    train: bool = True


@dataclass(frozen=True)
class MicrobatchConfig:
    max_samples: int | None = None
    max_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.max_samples is None and self.max_tokens is None:
            raise ConfigError("Configure max_samples or max_tokens.")
        if self.max_samples is not None and self.max_tokens is not None:
            raise ConfigError("max_samples and max_tokens are mutually exclusive.")
        if self.max_samples is not None and self.max_samples <= 0:
            raise ConfigError("max_samples must be positive.")
        if self.max_tokens is not None and self.max_tokens <= 0:
            raise ConfigError("max_tokens must be positive.")


@dataclass(frozen=True)
class ReferenceConfig:
    model: HFModelConfig
    optimizations: LanguageModelOptimizationsConfig
    microbatch: MicrobatchConfig
    parameter_offload: bool = False


@dataclass(frozen=True)
class ActorConfig:
    model: HFModelConfig
    optimizations: LanguageModelOptimizationsConfig
    microbatch: MicrobatchConfig
    optimizer: OptimizerConfigRegistry
    scheduler: LRSchedulerConfig
    scheduler_total_steps: int
    max_grad_norm: float
    parameter_offload: bool = False
    optimizer_offload: bool = False
    router_replay: bool = False
    mtp: ActorMTPConfig | None = None
    pinned_offload: bool = False

    def __post_init__(self) -> None:
        if self.scheduler_total_steps <= 0:
            raise ConfigError("scheduler_total_steps must be positive.")
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm < 0:
            raise ConfigError("max_grad_norm must be a non-negative finite float.")


@dataclass(frozen=True)
class RuntimeConfig:
    actor: ActorConfig | None = None
    reference: ReferenceConfig | None = None
    fused_lm_head_impl: Literal["liger", "fused_entropy", "torch"] = "fused_entropy"

    def __post_init__(self) -> None:
        if self.fused_lm_head_impl not in ("liger", "fused_entropy", "torch"):
            raise ConfigError(f"Unknown fused_lm_head_impl: {self.fused_lm_head_impl!r}")
        if self.actor is None and self.reference is None:
            raise ConfigError("At least one of actor or reference must be configured.")


# YDT config registries install their tagged-union hooks on this converter.
# ``Converter.copy()`` does not preserve those exact type-alias hooks.
_CONVERTER = cattrs.global_converter


def _format_config_error(error: BaseException, expected_type: type | None) -> str:
    if isinstance(error, ValueError) and str(error):
        return str(error)
    return default_format_exception(error, expected_type)


def structure_config(value: Mapping[str, object]) -> RuntimeConfig:
    """Structure a plain mapping without retaining caller-owned containers."""
    raw = dict(value)
    try:
        return _CONVERTER.structure(raw, RuntimeConfig)
    except BaseValidationError as error:
        details = "; ".join(cattrs.transform_error(error, format_exception=_format_config_error))
        raise ConfigError(f"Invalid ydt-rl configuration: {details}") from error
    except (TypeError, ValueError) as error:
        raise ConfigError(f"Invalid ydt-rl configuration: {error}") from error


def unstructure_config(config: RuntimeConfig) -> dict[str, Any]:
    return cast("dict[str, Any]", _CONVERTER.unstructure(config))


def snapshot_config(config: RuntimeConfig) -> RuntimeConfig:
    """Deep-copy nested mutable ``ydt-core`` configs for runtime ownership."""
    return structure_config(unstructure_config(config))


def _load_model_config_cls(
    model: HFModelConfig,
    role: str,
) -> type[HFConvertibleModelConfig]:
    config_path = model.local_path / "config.json"
    if not config_path.is_file():
        raise ConfigError(f"{role}.model.local_path has no config.json: {config_path}")
    try:
        hf_config = AutoConfig.from_pretrained(
            str(model.local_path),
            trust_remote_code=False,
        )
    except (OSError, ValueError) as error:
        raise ConfigError(f"Cannot load {config_path}: {error}") from error
    try:
        model_config_cls = get_model_config_cls(
            str(hf_config.model_type),
            has_vision_config=getattr(hf_config, "vision_config", None) is not None,
        )
    except ValueError as error:
        raise ConfigError(f"{role} {error}") from error
    return model_config_cls


def _validate_expert_parallelism(
    optimizations: LanguageModelOptimizationsConfig,
    role: str,
    model_config_cls: type[HFConvertibleModelConfig],
) -> None:
    parallelism = optimizations.parallelism
    assert parallelism is not None
    ep = parallelism.ep
    assert ep is not None

    if not issubclass(model_config_cls, MOE_CONFIG_TYPES):
        raise ConfigError(f"{role} expert parallelism requires a supported MoE model.")
    if not isinstance(parallelism.fsdp, (FSDP2Config, YaFSDPConfig)):
        raise ConfigError(f"{role} expert parallelism requires FSDP2 or YaFSDP.")
    if not isinstance(ep.ep_impl, AllGatherEPConfig):
        raise ConfigError(f"{role} expert parallelism supports only AllGatherEP.")


def _validate_cp(
    degree: int,
    topology: Topology,
    role: str,
) -> None:
    if degree < 1:
        raise ConfigError(f"{role} context parallelism degree must be positive.")
    if topology.world_size % degree != 0:
        raise ConfigError(
            f"{role} context parallelism degree ({degree}) must divide world size ({topology.world_size})."
        )


def _validate_parallelism_scaffold(
    optimizations: LanguageModelOptimizationsConfig,
    topology: Topology,
    role: str,
    model_config_cls: type[HFConvertibleModelConfig],
) -> None:
    parallelism = optimizations.parallelism
    if parallelism is not None:
        if parallelism.world_size != -1:
            raise ConfigError(
                f"{role}.optimizations.parallelism.world_size must remain -1; topology supplies world size."
            )
        if parallelism.dp_workers != -1:
            raise ConfigError(f"{role}.optimizations.parallelism.dp_workers must remain -1.")
        if parallelism.cp is not None:
            _validate_cp(parallelism.cp.degree, topology, role)
        if parallelism.experimental_pp is not None:
            raise ConfigError(f"{role} pipeline parallelism is not supported.")

        if parallelism.ep is not None:
            _validate_expert_parallelism(
                optimizations,
                role,
                model_config_cls,
            )

    if topology.world_size == 1:
        if parallelism is not None and parallelism.fsdp is not None:
            raise ConfigError(f"{role} must not configure FSDP for single-GPU use.")
        return

    if parallelism is None or parallelism.fsdp is None:
        raise ConfigError(f"{role} must configure FSDP for multi-GPU DP.")
    fsdp = parallelism.fsdp
    if not isinstance(fsdp, (FSDP2Config, YaFSDPConfig)):
        raise ConfigError(f"{role} must use FSDP2 or YaFSDP.")
    if isinstance(fsdp, FSDP2Config) and fsdp.yccl:
        raise ConfigError(f"{role} YCCL is supported only with YaFSDP.")
    if not fsdp.reshard_after_forward:
        raise ConfigError(f"{role} FSDP must reshard after forward.")


def _validate_optimizations(
    optimizations: LanguageModelOptimizationsConfig,
    topology: Topology,
    role: str,
    model_config_cls: type[HFConvertibleModelConfig],
) -> None:
    if adapter := POLICY_ADAPTERS.get(model_config_cls):
        adapter.validate(optimizations, role)
    if optimizations.fp8 is not None:
        raise ConfigError(f"{role}.optimizations.fp8 is not supported.")
    _validate_parallelism_scaffold(
        optimizations,
        topology,
        role,
        model_config_cls,
    )


def _validate_router_replay(
    actor: ActorConfig,
    model_config_cls: type[HFConvertibleModelConfig],
) -> None:
    if not actor.router_replay:
        return
    if not issubclass(model_config_cls, MOE_CONFIG_TYPES):
        raise ConfigError("R3 requires a supported MoE language model.")
    parallelism = actor.optimizations.parallelism
    if parallelism is not None and parallelism.ep is not None:
        if parallelism.ep.token_drop_capacity_factor is not None:
            raise ConfigError("R3 does not support token-dropping expert parallelism.")


def validate_config(config: RuntimeConfig, topology: Topology) -> None:
    """Validate the distributed/offload scaffold for the launcher topology."""
    if config.actor is not None:
        model_config_cls = _load_model_config_cls(config.actor.model, "actor")
        if config.actor.mtp is not None and not supports_mtp(model_config_cls):
            raise ConfigError(f"MTP is not supported for {model_config_cls.__name__}.")
        _validate_router_replay(config.actor, model_config_cls)
        _validate_optimizations(
            config.actor.optimizations,
            topology,
            "actor",
            model_config_cls,
        )
        optimizer = config.actor.optimizer
        if isinstance(optimizer, PairedOptimizerConfig):
            if not isinstance(optimizer.first, MuonConfig) or not isinstance(optimizer.second, AdamWConfig):
                raise ConfigError("The actor optimizer pair must be Muon followed by AdamW.")
            parallelism = config.actor.optimizations.parallelism
            if (
                topology.world_size < 2
                or parallelism is None
                or not isinstance(parallelism.fsdp, YaFSDPConfig)
            ):
                raise ConfigError("The Muon actor requires YaFSDP on at least two ranks.")
        elif not isinstance(optimizer, AdamWConfig):
            raise ConfigError("The actor supports AdamW or a Muon/AdamW pair.")
    if config.reference is not None:
        model_config_cls = _load_model_config_cls(config.reference.model, "reference")
        _validate_optimizations(
            config.reference.optimizations,
            topology,
            "reference",
            model_config_cls,
        )
