# flake8: noqa: F722
import abc
from typing import TYPE_CHECKING

import attrs
import torch
from jaxtyping import Float

from ydt_core.compile import CompileConfig, CompiledModuleBase
from ydt_core.data.batch import Batch
from ydt_core.nn.modules import ModuleBase, ModuleConfigBase

if TYPE_CHECKING:
    from _typeshed import DataclassInstance


@attrs.define(slots=False)
class LossConfigBase[PredT: torch.Tensor | DataclassInstance, BatchT: Batch](
    ModuleConfigBase["LossModuleBase[PredT, BatchT] | FusedLossModuleBase[BatchT]"]
): ...


class LossModuleBase[PredT: torch.Tensor | DataclassInstance, BatchT: Batch](
    CompiledModuleBase[CompileConfig], ModuleBase
):
    @abc.abstractmethod
    def forward(
        self,
        pred: PredT,
        /,
        *,
        batch: BatchT,
    ) -> Float[torch.Tensor, ""]: ...


class FusedLossModuleBase[BatchT: Batch](CompiledModuleBase[CompileConfig], ModuleBase):
    @abc.abstractmethod
    def forward(
        self,
        hidden: torch.Tensor,
        /,
        *,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        logit_softcap: float | None,
        batch: BatchT,
    ) -> Float[torch.Tensor, ""]: ...
