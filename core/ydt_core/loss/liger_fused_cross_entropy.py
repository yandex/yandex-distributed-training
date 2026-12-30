# flake8: noqa: F722
from typing import ClassVar, cast

import attrs
import torch
from beartype import beartype
from jaxtyping import Bool, Float, Int

from ydt_core.data.batch import LMBatchBase
from ydt_core.data.sample import LMSample
from ydt_core.experimental.distributed.pipeline_parallel.common import CROSS_ENTROPY_TAG
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_module_factory,
)
from ydt_core.jaxtyping import jaxtyped
from ydt_core.loss._base import FusedLossModuleBase, LossConfigBase
from ydt_core.loss._cross_entropy_base import masked_loss_sum, source_data_for_metrics


@attrs.define(slots=False)
class LigerFusedCrossEntropyLossConfig(
    LossConfigBase[torch.Tensor, LMBatchBase[LMSample]]
):
    type: ClassVar[str] = "LigerFusedCrossEntropyLoss"

    def build_module(self) -> "LigerFusedCrossEntropyLoss":
        return LigerFusedCrossEntropyLoss()


@pp_module_factory("GPU", op_name=CROSS_ENTROPY_TAG)
class LigerFusedCrossEntropyLoss(FusedLossModuleBase[LMBatchBase[LMSample]]):
    def __init__(self) -> None:
        super().__init__()
        from liger_kernel.transformers.functional import (  # noqa: PLC0415
            liger_fused_linear_cross_entropy,
        )

        self._liger_fused_linear_cross_entropy = torch.compiler.disable(  # type: ignore[no-untyped-call]
            liger_fused_linear_cross_entropy
        )

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        hidden: Float[torch.Tensor, "t h"],
        /,
        *,
        weight: Float[torch.Tensor, "v h"],
        bias: Float[torch.Tensor, " v"] | None,
        logit_softcap: float | None = None,
        batch: LMBatchBase[LMSample] | None = None,
        labels: Int[torch.Tensor, " t"] | None = None,
        loss_mask: Bool[torch.Tensor, " t"] | None = None,
        per_token_loss_weights: Float[torch.Tensor, " t"] | None = None,
    ) -> Float[torch.Tensor, ""]:
        if logit_softcap is not None:
            raise ValueError("Liger fused cross entropy does not support logit_softcap")
        if batch is not None:
            labels = batch.labels
            loss_mask = batch.loss_mask
            per_token_loss_weights = batch.per_token_loss_weights
        if labels is None:
            raise ValueError("Fused cross entropy requires labels")
        loss = cast(
            "torch.Tensor",
            self._liger_fused_linear_cross_entropy(
                hidden,
                weight,
                labels,
                bias=bias,
                reduction="none",
            ),
        )
        return masked_loss_sum(
            loss,
            loss_mask,
            per_token_loss_weights,
            source_data=source_data_for_metrics(batch, self),
            activation_stats=self,
        )
