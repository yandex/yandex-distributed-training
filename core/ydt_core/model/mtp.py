# flake8: noqa: F722
from typing import override

import attrs
import torch
from beartype import beartype
from jaxtyping import Float

from ydt_core.compile import CompileConfig
from ydt_core.data.batch import LMBatchBase
from ydt_core.data.sample import LMSample
from ydt_core.jaxtyping import jaxtyped
from ydt_core.loss.mtp import MTPLoss, MTPLossConfig
from ydt_core.nn.models.mtp import ModelWithMTPBase, ModelWithMTPHeadConfigBase, MTPPred

from ._base import TrainModel, TrainModelConfigBase, scale_loss


@attrs.define(slots=False)
class MTPTrainModelConfigBase[
    BatchT: LMBatchBase[LMSample],
    CompileConfigT: CompileConfig,
](TrainModelConfigBase[BatchT, MTPPred, CompileConfigT]):
    base: ModelWithMTPHeadConfigBase[BatchT, CompileConfigT] = attrs.field(kw_only=True)
    loss: MTPLossConfig = attrs.field(factory=MTPLossConfig)

    def build_module(self) -> "MTPTrainModel[BatchT, CompileConfigT]":
        return MTPTrainModel(self)


class MTPTrainModel[BatchT: LMBatchBase[LMSample], CompileConfigT: CompileConfig](
    TrainModel[BatchT, MTPPred, CompileConfigT]
):
    base: ModelWithMTPBase[BatchT, CompileConfigT]
    loss: MTPLoss

    @override
    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        /,
        *,
        batch: BatchT,
        masked_loss_scale_factor: float | Float[torch.Tensor, ""] | None = None,
        loss_scale_factor: float | Float[torch.Tensor, ""] | None = None,
    ) -> Float[torch.Tensor, ""]:
        if self.loss.is_fused:
            losses = self.base(
                batch=batch,
                output_function=self.loss.base_output_function,
                mtp_output_function=self.loss.mtp_output_function,
                loss_scale_factor=loss_scale_factor,
            )
            loss = self.loss.combine(losses, batch=batch)
        else:
            pred = self.base(batch=batch, loss_scale_factor=loss_scale_factor)
            loss = self.loss(pred, batch=batch)

        return scale_loss(loss, masked_loss_scale_factor)
