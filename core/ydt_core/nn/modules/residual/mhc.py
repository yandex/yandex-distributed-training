from __future__ import annotations

from typing import ClassVar, NamedTuple

import attrs
import torch

from ._base import FinalResidualRead, ResidualConfigBase, ResidualRead, ResidualWrite
from .single_pass_mhc._common import (
    MHCCoefficients,
    MHCConfigBase,
    MHCModule,
    expand_streams,
)
from .single_pass_mhc.kernels import autocast


class MHCWriteInput(NamedTuple):
    streams: torch.Tensor
    post: torch.Tensor
    combination: torch.Tensor


class MHCInitialState(torch.nn.Module):
    def __init__(self, num_streams: int) -> None:
        super().__init__()
        self.num_streams = num_streams

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return expand_streams(embeddings, self.num_streams)


@attrs.define(frozen=True, slots=True)
class MHCConfig(MHCConfigBase, ResidualConfigBase[torch.Tensor, MHCWriteInput]):
    type: ClassVar = "MHC"

    def build_initial_state(self) -> MHCInitialState:
        return MHCInitialState(self.num_streams)

    def build(self, *, dim: int, index: int | None) -> tuple[MHCRead, MHCWrite]:
        self.validate_index(index)
        return MHCRead(dim, self), MHCWrite(dim, self)

    def build_final_read(self, *, dim: int) -> FinalMHCRead:
        return FinalMHCRead(dim, self)


class MHCRead(MHCCoefficients, ResidualRead[torch.Tensor, MHCWriteInput]):
    def project(self, streams: torch.Tensor) -> torch.Tensor:
        return self.impl.regular_project(streams, self.fn)

    def forward(self, streams: torch.Tensor) -> tuple[torch.Tensor, MHCWriteInput]:
        x, post, combination = self.impl.read(streams, self.fn, self.scale, self.base)
        return x, MHCWriteInput(streams, post, combination)


class MHCWrite(MHCModule, ResidualWrite[torch.Tensor, MHCWriteInput]):
    def forward(self, write_input: MHCWriteInput, x: torch.Tensor) -> torch.Tensor:
        return self.impl.post(
            write_input.streams,
            x,
            write_input.post,
            write_input.combination,
        )


class FinalMHCRead(MHCCoefficients, FinalResidualRead[torch.Tensor]):
    hf_prefix: ClassVar[str] = "hc_head_"

    def __init__(self, dim: int, config: MHCConfig):
        super().__init__(dim, config, head=True)

    @autocast(device_type="cuda", enabled=False)
    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        mixes = self.project(streams)
        scale, base = self.scale.float(), self.base.float()
        pre = self.impl.head_mix(mixes, scale, base)
        return self.impl.collapse(streams, pre)
