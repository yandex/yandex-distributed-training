# flake8: noqa: F722
from typing import ClassVar, Self

import attrs
import torch
from beartype import beartype
from jaxtyping import Bool, Float, Int

from ydt_core.compile import CompileConfig
from ydt_core.data.batch import LMBatchBase
from ydt_core.data.sample import LMSample
from ydt_core.experimental.distributed.pipeline_parallel.common import CROSS_ENTROPY_TAG
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_module_factory,
)
from ydt_core.jaxtyping import jaxtyped
from ydt_core.loss._base import FusedLossModuleBase, LossConfigBase
from ydt_core.loss._cross_entropy_base import (
    save_source_losses,
    source_data_for_metrics,
)
from ydt_core.nn.modules.output import project_logits


@attrs.define(slots=False)
class AutoChunkedFusedCrossEntropyLossConfig(
    LossConfigBase[torch.Tensor, LMBatchBase[LMSample]]
):
    type: ClassVar[str] = "AutoChunkedFusedCrossEntropyLoss"

    def build_module(self) -> "AutoChunkedFusedCrossEntropyLoss":
        return AutoChunkedFusedCrossEntropyLoss()


def _linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    labels: torch.Tensor,
    loss_mask: torch.Tensor | None,
    per_token_loss_weights: torch.Tensor | None,
    collect_token_losses: bool,
    logit_softcap: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    logits = project_logits(hidden, weight, bias, logit_softcap)
    loss = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
    if per_token_loss_weights is not None:
        loss = loss * per_token_loss_weights
    if loss_mask is not None:
        # AutoChunker's backward scaling rule needs the scaled value in the
        # true branch of where; masked_fill(~mask, 0) prevents chunking.
        loss = torch.where(loss_mask, loss, 0.0)
    return loss.sum(), loss.detach() if collect_token_losses else None


@pp_module_factory("GPU", op_name=CROSS_ENTROPY_TAG)
class AutoChunkedFusedCrossEntropyLoss(FusedLossModuleBase[LMBatchBase[LMSample]]):
    def __init__(self) -> None:
        super().__init__()
        self._compiled_loss = torch.compile(
            _linear_cross_entropy,
            fullgraph=True,
            dynamic=False,
            options={
                "auto_chunker.enable": True,
                # Chunk when output/input bytes > 2, counting head weights as input.
                # Chosen for BF16 Qwen3.5-35B-A3B / Qwen3.8-Flash-Next at 16K tokens/GPU.
                "auto_chunker.amplify_ratio_threshold": 2,
            },
        )

    def apply_compile(self, config: CompileConfig) -> Self:
        # Compilation is intrinsic to this backend, including when the rest
        # of the model is eager. An outer compile would lose its local options.
        return self

    # Keep runtime shape checks outside Dynamo; _compiled_loss explicitly
    # re-enters compilation inside this boundary.
    @torch.compiler.disable()  # type: ignore[no-untyped-call, misc]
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
        if batch is not None:
            labels = batch.labels
            loss_mask = batch.loss_mask
            per_token_loss_weights = batch.per_token_loss_weights
        if labels is None:
            raise ValueError("Fused cross entropy requires labels")
        source_data = source_data_for_metrics(batch, self)
        loss, token_losses = self._compiled_loss(
            hidden,
            weight,
            bias,
            labels,
            loss_mask,
            per_token_loss_weights,
            source_data is not None,
            logit_softcap,
        )
        if source_data is not None:
            assert token_losses is not None
            save_source_losses(token_losses, loss_mask, source_data, self)
        return loss
