# flake8: noqa: F722

from dataclasses import dataclass, replace
from typing import Self

import attrs
import torch
from beartype import beartype
from jaxtyping import Float, jaxtyped
from torch.export import register_dataclass

from ydt_core.compile import CompileConfig
from ydt_core.data.batch import LMBatchBase
from ydt_core.data.sample import LMSample
from ydt_core.distributed.context_parallel import CPModule
from ydt_core.experimental.distributed.pipeline_parallel.common import MTP_LOSS_TAG
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_func_factory,
    pp_module_factory,
)
from ydt_core.logging.metrics.metric import ReduceOp, TransformOp
from ydt_core.loss import LossConfig
from ydt_core.loss._base import (
    FusedLossModuleBase,
    LossConfigBase,
    LossModuleBase,
)
from ydt_core.loss.cross_entropy import CrossEntropyLossConfig
from ydt_core.nn.models.mtp import MTPPred, roll_along_group


@dataclass(frozen=True)
class _MTPOutputFunction:
    """PP restores both functions with the same MTPLoss via ModuleMeta.

    A bound method would be saved as an opaque CPUObjectMeta instead.
    """

    loss: "MTPLoss"
    future_tokens: bool

    def __call__(
        self,
        hidden: torch.Tensor,
        /,
        *,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        logit_softcap: float | None,
        batch: LMBatchBase[LMSample],
    ) -> torch.Tensor:
        if self.future_tokens:
            batch = prepare_mtp_targets(batch, self.loss.cp_comm_group)
        cross_entropy = self.loss.cross_entropy
        assert isinstance(cross_entropy, FusedLossModuleBase)
        loss = cross_entropy(
            hidden, weight=weight, bias=bias, logit_softcap=logit_softcap, batch=batch
        )
        if self.loss.activation_stats_enabled:
            mask = batch.loss_mask
            if mask is None:
                assert batch.labels is not None
                mask = batch.labels.new_full((), batch.labels.numel())
            self.loss.save_ce_stat(loss, mask, mtp=self.future_tokens)
        return loss


register_dataclass(
    _MTPOutputFunction, serialized_type_name="ydt_core.loss.mtp._MTPOutputFunction"
)


def prepare_mtp_targets[BatchT: LMBatchBase[LMSample]](
    batch: BatchT,
    group: torch.distributed.ProcessGroup | None,
    *,
    ignore_last_label: bool = False,
) -> BatchT:
    """Shift targets within each packed sequence, including across CP shards."""
    assert batch.labels is not None
    last_token_mask = compute_last_token_mask_for_shard(
        shard_length=batch.labels.shape[0],
        sequence_lengths=batch.sequence_data.lengths,
        group=group,
    )

    loss_mask = batch.loss_mask
    if loss_mask is None:
        loss_mask = torch.ones_like(batch.labels, dtype=torch.bool)
    if ignore_last_label:
        loss_mask = loss_mask & ~last_token_mask

    def shift(tensor: torch.Tensor) -> torch.Tensor:
        future = roll_along_group(tensor, shifts=-1, dims=0, group=group)
        return future.masked_fill(last_token_mask, 0)

    return replace(
        batch,
        labels=shift(batch.labels),
        loss_mask=shift(loss_mask),
        per_token_loss_weights=(
            shift(batch.per_token_loss_weights)
            if batch.per_token_loss_weights is not None
            else None
        ),
        source_data=None,
    )


@attrs.define(slots=False)
class MTPLossConfig(LossConfigBase[MTPPred, LMBatchBase[LMSample]]):
    cross_entropy: LossConfig = attrs.field(factory=CrossEntropyLossConfig)

    def build_module(self) -> "MTPLoss":
        return MTPLoss(self)


@pp_module_factory(physical_resource="GPU", op_name=MTP_LOSS_TAG)
class MTPLoss(
    CPModule,
    LossModuleBase[MTPPred, LMBatchBase[LMSample]],
):
    def __init__(self, config: MTPLossConfig) -> None:
        super().__init__()
        self.cross_entropy = config.cross_entropy.build_module()
        self.base_output_function = _MTPOutputFunction(self, future_tokens=False)
        self.mtp_output_function = _MTPOutputFunction(self, future_tokens=True)

    @property
    def is_fused(self) -> bool:
        return isinstance(self.cross_entropy, FusedLossModuleBase)

    def apply_compile(self, config: CompileConfig) -> Self:
        # Compiling MTPLoss as a whole fails in Inductor (ZELIBOBA-2245).
        self.cross_entropy.apply_compile(config)
        return self

    def save_ce_stat(
        self, loss: torch.Tensor, mask: torch.Tensor, *, mtp: bool
    ) -> None:
        self.save_activation_stat(
            name="mtp/ce_mtp" if mtp else "mtp/ce_base",
            value=(loss, mask),
            reduce_op=ReduceOp.SUM,
            transform=TransformOp.RATIO,
        )

    def save_accuracy_stat(
        self,
        name: str,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
    ) -> None:
        self.save_activation_stat(
            name=f"mtp/{name}",
            value=((predictions == targets) & mask, mask),
            reduce_op=ReduceOp.SUM,
            transform=TransformOp.RATIO,
        )

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        pred: MTPPred,
        /,
        *,
        batch: LMBatchBase[LMSample],
    ) -> Float[torch.Tensor, ""]:
        assert pred.mtp_output is not None
        assert not isinstance(self.cross_entropy, FusedLossModuleBase)
        future = prepare_mtp_targets(batch, self.cp_comm_group)
        loss_base = self.cross_entropy(pred.base_output, batch=batch)
        loss_mtp = self.cross_entropy(pred.mtp_output, batch=future)

        if self.activation_stats_enabled:
            assert batch.labels is not None
            assert future.labels is not None and future.loss_mask is not None
            loss_mask = batch.loss_mask
            if loss_mask is None:
                loss_mask = torch.ones_like(batch.labels, dtype=torch.bool)
            self.save_ce_stat(loss_base, loss_mask, mtp=False)
            self.save_ce_stat(loss_mtp, future.loss_mask, mtp=True)
            with torch.no_grad():
                base_tokens = pred.base_output.argmax(dim=-1)
                mtp_tokens = pred.mtp_output.argmax(dim=-1)
            self.save_accuracy_stat("acc_base_gt", base_tokens, batch.labels, loss_mask)
            self.save_accuracy_stat(
                "acc_mtp_gt", mtp_tokens, future.labels, future.loss_mask
            )
            next_base_tokens = roll_along_group(
                base_tokens, shifts=-1, dims=0, group=self.cp_comm_group
            )
            self.save_accuracy_stat(
                "acc_mtp_base", mtp_tokens, next_base_tokens, future.loss_mask
            )

        return self.combine(MTPPred(loss_base, loss_mtp), batch=batch)

    @pp_func_factory(physical_resource="GPU", op_name=MTP_LOSS_TAG)
    def combine(
        self,
        losses: MTPPred,
        *,
        batch: LMBatchBase[LMSample],
    ) -> torch.Tensor:
        loss_base, loss_mtp = losses.base_output, losses.mtp_output
        assert loss_mtp is not None
        return loss_base + loss_mtp * 0.1


def compute_last_token_mask_for_shard(
    shard_length: int,
    sequence_lengths: torch.Tensor,
    group: torch.distributed.ProcessGroup | None,
) -> torch.Tensor:
    assert sequence_lengths.ndim == 1
    unsharded_length = shard_length * (group.size() if group is not None else 1)
    torch._assert_async(
        sequence_lengths.sum() == unsharded_length
    )  # TODO(glikin): comment out?
    last_token_indices = torch.cumsum(sequence_lengths, dim=0) - 1
    unsharded_mask = mask_from_index(index=last_token_indices, size=unsharded_length)
    return select_shard(unsharded_mask, group=group, dim=0)


def mask_from_index(size: int, index: torch.Tensor) -> torch.Tensor:
    """Make one-dimensional bool mask which has 'True' at `index`.

    Basically, this is a syncrhonize-free version of:
    >>> mask = torch.ones(size, dtype=bool)
    >>> mask[index] = False  # this triggers cuda synchronization

    # TODO(glikin): add test for cuda sync
    """
    mask = torch.full(
        size=(size,), dtype=torch.bool, device=index.device, fill_value=False
    )
    mask.index_fill_(dim=0, index=index, value=True)
    return mask


def select_shard(
    tensor: torch.Tensor, dim: int, group: torch.distributed.ProcessGroup | None
) -> torch.Tensor:
    if group is None:
        return tensor
    return torch.chunk(tensor, dim=dim, chunks=group.size())[group.rank()]
