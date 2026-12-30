# flake8: noqa: F722
import abc
from typing import overload

import torch
from beartype import beartype
from jaxtyping import Bool, Float, Int

from ydt_core.data.batch import LMBatchBase, SourceData
from ydt_core.data.sample import LMSample
from ydt_core.distributed.context_parallel import CPModule
from ydt_core.jaxtyping import jaxtyped
from ydt_core.logging.metrics.activations import ActivationStatsMixin
from ydt_core.logging.metrics.metric import ReduceOp, TransformOp
from ydt_core.loss._base import LossModuleBase


class CrossEntropyFunctionBase(
    CPModule, LossModuleBase[torch.Tensor, LMBatchBase[LMSample]]
):
    @abc.abstractmethod
    def _calculate_loss(
        self,
        pred: Float[torch.Tensor, "t v"],
        labels: Int[torch.Tensor, " t"],
    ) -> Float[torch.Tensor, " t"]: ...

    @overload
    def forward(
        self,
        pred: Float[torch.Tensor, "t v"],
        /,
        *,
        labels: Int[torch.Tensor, " t"],
        loss_mask: Bool[torch.Tensor, " t"] | None = None,
        per_token_loss_weights: Float[torch.Tensor, " t"] | None = None,
    ) -> Float[torch.Tensor, ""]: ...

    @overload
    def forward(
        self,
        pred: Float[torch.Tensor, "t v"],
        /,
        *,
        batch: LMBatchBase[LMSample],
    ) -> Float[torch.Tensor, ""]: ...

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        pred: Float[torch.Tensor, "t v"],
        *,
        batch: LMBatchBase[LMSample] | None = None,
        labels: Int[torch.Tensor, " t"] | None = None,
        loss_mask: Bool[torch.Tensor, " t"] | None = None,
        per_token_loss_weights: Float[torch.Tensor, " t"] | None = None,
    ) -> Float[torch.Tensor, ""]:
        if batch is not None:
            labels = batch.labels
            loss_mask = batch.loss_mask
            per_token_loss_weights = batch.per_token_loss_weights
        assert labels is not None
        loss = self._calculate_loss(pred, labels)
        return masked_loss_sum(
            loss,
            loss_mask,
            per_token_loss_weights,
            source_data=source_data_for_metrics(batch, self),
            activation_stats=self,
        )


def masked_loss_sum(
    loss: torch.Tensor,
    loss_mask: torch.Tensor | None,
    per_token_loss_weights: torch.Tensor | None,
    *,
    source_data: SourceData | None,
    activation_stats: ActivationStatsMixin,
) -> torch.Tensor:
    if per_token_loss_weights is not None:
        loss = loss.mul(per_token_loss_weights)
    if loss_mask is not None:
        loss = loss.masked_fill(loss_mask.logical_not(), 0)
    if source_data is not None:
        save_source_losses(loss, loss_mask, source_data, activation_stats)
    return loss.sum()


def source_data_for_metrics(
    batch: LMBatchBase[LMSample] | None, activation_stats: ActivationStatsMixin
) -> SourceData | None:
    if (
        batch is None
        or not activation_stats.training
        or not activation_stats.activation_stats_enabled
    ):
        return None
    source_data = batch.source_data
    if source_data is None or source_data.target_source_indices is None:
        return None
    return source_data


def save_source_losses(
    masked_loss: torch.Tensor,
    loss_mask: torch.Tensor | None,
    source_data: SourceData,
    activation_stats: ActivationStatsMixin,
) -> None:
    indices = source_data.target_source_indices
    assert indices is not None
    num_sources = len(source_data.source_tags)
    losses = masked_loss.detach()
    if losses.dtype in (torch.float16, torch.bfloat16):
        losses = losses.float()
    sums = losses.new_zeros(num_sources).index_add(0, indices, losses)
    # Count local CP targets, including tokens with zero loss weight.
    valid = (
        torch.ones_like(indices, dtype=torch.long)
        if loss_mask is None
        else loss_mask.long()
    )
    counts = valid.new_zeros(num_sources).index_add(0, indices, valid)
    for i, tag in enumerate(source_data.source_tags):
        activation_stats.save_activation_stat(
            # Keep the existing plot names. RATIO does not append the reduction suffix.
            f"source/{tag}/sum",
            (sums[i], counts[i]),
            ReduceOp.SUM,
            transform=TransformOp.RATIO,
        )
