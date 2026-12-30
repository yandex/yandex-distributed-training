from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import attrs
import torch

from ydt_core.experimental.distributed.pipeline_parallel.common import RESIDUAL_ADD_TAG
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_func_factory,
)
from ydt_core.nn import flops

from ._base import (
    FinalResidualRead,
    ResidualConfigBase,
    ResidualRead,
    ResidualWrite,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


class StandardResidualRead(
    ResidualRead[torch.Tensor, torch.Tensor],
):
    def forward(
        self,
        read_input: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return read_input, read_input


class FinalStandardResidualRead(FinalResidualRead[torch.Tensor]):
    def forward(self, read_input: torch.Tensor) -> torch.Tensor:
        return read_input


class StandardResidualWrite(
    ResidualWrite[torch.Tensor, torch.Tensor],
):
    def forward(
        self,
        write_input: torch.Tensor,
        x: torch.Tensor,
    ) -> torch.Tensor:
        return residual_add(write_input, x)


@pp_func_factory(physical_resource="GPU", op_name=RESIDUAL_ADD_TAG)
def residual_add(residual: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return (residual + x).to(residual.dtype)


@attrs.define(frozen=True, slots=True)
class StandardResidualConfig(
    ResidualConfigBase[torch.Tensor, torch.Tensor],
):
    type: ClassVar = "Standard"

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        dim: int,
        num_sublayers: int,
        include_final_read: bool = True,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        """Identity reads and pointwise residual adds contain no contractions."""
        return flops.FlopCount()

    def build(
        self,
        *,
        dim: int,
        index: int | None,
    ) -> tuple[StandardResidualRead, StandardResidualWrite]:
        return StandardResidualRead(), StandardResidualWrite()

    def build_final_read(self, *, dim: int) -> FinalStandardResidualRead:
        return FinalStandardResidualRead()
