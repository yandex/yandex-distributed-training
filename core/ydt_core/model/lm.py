from typing import ClassVar

import attrs
import cattrs
import torch
import tyro
from cattrs.strategies import configure_tagged_union

from ydt_core.data.batch import LMBatchBase
from ydt_core.data.sample import LMSample
from ydt_core.distributed.activation_checkpointing import ActivationCheckpointingConfig
from ydt_core.loss import LossConfig as LMLossConfig
from ydt_core.loss.cross_entropy import CrossEntropyLossConfig
from ydt_core.loss.liger_fused_cross_entropy import LigerFusedCrossEntropyLossConfig
from ydt_core.nn import flops
from ydt_core.nn.models import (
    HFLanguageModelConfigRegistry,
    LanguageModelConfigRegistry,
)
from ydt_core.nn.models.language_model import (
    LanguageModelCompileConfig,
)
from ydt_core.nn.models.mtp import LMWithMTPConfigRegistry
from ydt_core.optimizations import OptimizationsConfig

from ._base import TrainModelCompileConfig, TrainModelConfigBase
from .mtp import MTPTrainModelConfigBase


@attrs.define(slots=False)
class LMTrainModelConfigBase(
    TrainModelConfigBase[
        LMBatchBase[LMSample], torch.Tensor, LanguageModelCompileConfig
    ]
):
    loss: LMLossConfig = attrs.field(factory=CrossEntropyLossConfig)

    def flops_per_batch(
        self,
        batch: LMBatchBase[LMSample],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        return self.base.flops_per_batch(batch.sequence_data, precision=precision)

    def recompute_flops_per_batch(
        self,
        batch: LMBatchBase[LMSample],
        config: ActivationCheckpointingConfig | None = None,
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        return self.base.recompute_flops_per_batch(
            batch.sequence_data, config, precision=precision
        )


@attrs.define(slots=False)
class LMTrainModelConfig(LMTrainModelConfigBase):
    type: ClassVar[str] = "LM"
    base: LanguageModelConfigRegistry = tyro.constructors.MISSING_NONPROP

    def recompute_flops_per_batch(
        self,
        batch: LMBatchBase[LMSample],
        config: ActivationCheckpointingConfig | None = None,
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        return self.base.recompute_flops_per_batch(
            batch.sequence_data,
            config,
            precision=precision,
            recompute_logits=isinstance(self.loss, LigerFusedCrossEntropyLossConfig),
        )


@attrs.define(slots=False)
class HFLMTrainModelConfig(LMTrainModelConfigBase):
    type: ClassVar[str] = "HF-LM"
    base: HFLanguageModelConfigRegistry = tyro.constructors.MISSING_NONPROP


@attrs.define(slots=False)
class MTPLMTrainModelConfig(
    MTPTrainModelConfigBase[LMBatchBase[LMSample], LanguageModelCompileConfig],
):
    type: ClassVar[str] = "MTP-LM"
    base: LMWithMTPConfigRegistry = attrs.field(kw_only=True)

    def recompute_flops_per_batch(
        self,
        batch: LMBatchBase[LMSample],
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


type LMTrainModelConfigRegistry = (
    LMTrainModelConfig | HFLMTrainModelConfig | MTPLMTrainModelConfig
)

configure_tagged_union(
    LMTrainModelConfigRegistry,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
)


@attrs.define(slots=False)
class LMTrainModelCompileConfig(TrainModelCompileConfig[LanguageModelCompileConfig]):
    base: LanguageModelCompileConfig | None = None


@attrs.define(slots=False)
class LMTrainModelOptimizationsConfig(
    OptimizationsConfig[TrainModelCompileConfig[LanguageModelCompileConfig]]
):
    compile: LMTrainModelCompileConfig | None = None
