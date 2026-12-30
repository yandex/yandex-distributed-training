from typing import ClassVar, Literal

import attrs
import cattrs
import torch
import torch.nn as nn
import tyro
from cattrs.strategies import configure_tagged_union

from ydt_core.data.vlm.batch import VLMBatch
from ydt_core.distributed.activation_checkpointing import ActivationCheckpointingConfig
from ydt_core.distributed.parallel_dims import ParallelDims
from ydt_core.loss import LossConfig
from ydt_core.loss.cross_entropy import CrossEntropyLossConfig
from ydt_core.loss.liger_fused_cross_entropy import LigerFusedCrossEntropyLossConfig
from ydt_core.nn import flops
from ydt_core.nn.models.language_model import LanguageModelCompileConfig
from ydt_core.nn.models.vlm import VLMConfigRegistry
from ydt_core.nn.models.vlm.base import VLM
from ydt_core.nn.models.vlm.mtp import VLMWithMTPConfigRegistry
from ydt_core.nn.modules.rope import VisionRotaryEmbedding
from ydt_core.nn.modules.rope_impl import TorchVisionRoPEImpl, TritonVisionRoPEImpl
from ydt_core.optimizations import OptimizationsConfig

from ._base import TrainModelCompileConfig, TrainModelConfigBase
from .lm import LMTrainModelCompileConfig
from .mtp import MTPTrainModelConfigBase


@attrs.define(slots=False)
class VLMTrainModelConfigBase(
    TrainModelConfigBase[VLMBatch, torch.Tensor, LanguageModelCompileConfig]
):
    loss: LossConfig = attrs.field(factory=CrossEntropyLossConfig)


@attrs.define(slots=False)
class VLMTrainModelConfig(VLMTrainModelConfigBase):
    type: ClassVar[str] = "VLM"
    base: VLMConfigRegistry = tyro.constructors.MISSING_NONPROP

    def recompute_flops_per_batch(
        self,
        batch: VLMBatch,
        config: ActivationCheckpointingConfig | None = None,
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        return self.base.recompute_flops_per_batch(
            batch,
            config,
            precision=precision,
            recompute_logits=isinstance(self.loss, LigerFusedCrossEntropyLossConfig),
        )


@attrs.define(slots=False)
class MTPVLMTrainModelConfig(
    MTPTrainModelConfigBase[VLMBatch, LanguageModelCompileConfig]
):
    type: ClassVar[str] = "MTP-VLM"
    base: VLMWithMTPConfigRegistry = attrs.field(kw_only=True)

    def recompute_flops_per_batch(
        self,
        batch: VLMBatch,
        config: ActivationCheckpointingConfig | None = None,
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        return self.base.recompute_flops_per_batch(
            batch,
            config,
            precision=precision,
            recompute_logits=isinstance(
                self.loss.cross_entropy, LigerFusedCrossEntropyLossConfig
            ),
        )


type VLMTrainModelConfigRegistry = VLMTrainModelConfig | MTPVLMTrainModelConfig

configure_tagged_union(
    VLMTrainModelConfigRegistry,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
)


@attrs.define(slots=False)
class VisionBalancingConfig:
    def apply(self, model: nn.Module) -> None:
        vlm_modules = [module for module in model.modules() if isinstance(module, VLM)]
        if len(vlm_modules) > 1:
            raise ValueError(
                f"vision_balancing expected at most one VLM, got {len(vlm_modules)}"
            )
        for vlm in vlm_modules:
            vlm.enable_vision_balancing()


@attrs.define(slots=False)
class VLMTrainModelOptimizationsConfig(
    OptimizationsConfig[TrainModelCompileConfig[LanguageModelCompileConfig]]
):
    compile: LMTrainModelCompileConfig | None = None
    vision_balancing: VisionBalancingConfig | None = None
    vision_rope_impl: Literal["torch", "triton"] = "triton"

    def apply(
        self,
        model: nn.Module,
        *,
        parallel_dims: ParallelDims | None = None,
        skip_init: bool = False,
    ) -> None:
        vision_rope_classes = {
            "torch": TorchVisionRoPEImpl,
            "triton": TritonVisionRoPEImpl,
        }
        for module in model.modules():
            if isinstance(module, VisionRotaryEmbedding):
                module.impl = vision_rope_classes[self.vision_rope_impl]()
        if self.vision_balancing is not None:
            self.vision_balancing.apply(model)
        super().apply(model, parallel_dims=parallel_dims, skip_init=skip_init)
