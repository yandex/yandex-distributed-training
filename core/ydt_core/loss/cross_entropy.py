# flake8: noqa: F722
from typing import ClassVar

import attrs
import torch
from beartype import beartype
from jaxtyping import Float, Int

from ydt_core.data.batch import LMBatchBase
from ydt_core.data.sample import LMSample
from ydt_core.experimental.distributed.pipeline_parallel.common import CROSS_ENTROPY_TAG
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_module_factory,
)
from ydt_core.jaxtyping import jaxtyped
from ydt_core.loss._base import LossConfigBase
from ydt_core.loss._cross_entropy_base import CrossEntropyFunctionBase


@attrs.define(slots=False)
class CrossEntropyLossConfig(LossConfigBase[torch.Tensor, LMBatchBase[LMSample]]):
    type: ClassVar = "CrossEntropyLoss"

    def build_module(self) -> "CrossEntropyLoss":
        return CrossEntropyLoss()


@pp_module_factory(physical_resource="GPU", op_name=CROSS_ENTROPY_TAG)
class CrossEntropyLoss(CrossEntropyFunctionBase):
    """Common cross-entropy loss function for Transformer models training."""

    @jaxtyped(typechecker=beartype)
    def _calculate_loss(
        self,
        pred: Float[torch.Tensor, "t v"],
        labels: Int[torch.Tensor, " t"],
    ) -> Float[torch.Tensor, " t"]:
        return torch.nn.functional.cross_entropy(pred, labels, reduction="none")
