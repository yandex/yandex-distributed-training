from __future__ import annotations

from typing import ClassVar, NamedTuple

import attrs
import torch

from ydt_core.nn.modules.residual._base import (
    FinalResidualRead,
    ResidualConfigBase,
    ResidualRead,
    ResidualWrite,
)

from ._common import (
    MHCCoefficients,
    MHCConfigBase,
    MHCModule,
    expand_streams,
)
from .impl import TorchMHCImpl


class SinglePassMHCState(NamedTuple):
    streams: torch.Tensor
    incoming: torch.Tensor


class SinglePassMHCWriteInput(NamedTuple):
    streams: torch.Tensor
    post: torch.Tensor
    combination: torch.Tensor
    next_incoming: torch.Tensor


def initialize_mhc(x: torch.Tensor, num_streams: int) -> SinglePassMHCState:
    streams = expand_streams(x, num_streams)
    incoming = x.new_zeros(*x.shape[:-1], num_streams, dtype=torch.float32)
    incoming[..., 0] = 1
    return SinglePassMHCState(streams, incoming)


def collapse_mhc(state: SinglePassMHCState) -> torch.Tensor:
    return TorchMHCImpl.collapse(state.streams, state.incoming)


class SinglePassMHCInitialState(torch.nn.Module):
    def __init__(self, num_streams: int) -> None:
        super().__init__()
        self.num_streams = num_streams

    def forward(self, embeddings: torch.Tensor) -> SinglePassMHCState:
        return initialize_mhc(embeddings, self.num_streams)


@attrs.define(frozen=True, slots=True)
class SinglePassMHCConfig(
    MHCConfigBase, ResidualConfigBase[SinglePassMHCState, SinglePassMHCWriteInput]
):
    type: ClassVar = "SinglePassMHC"

    def build_initial_state(self) -> SinglePassMHCInitialState:
        return SinglePassMHCInitialState(self.num_streams)

    def build(
        self, *, dim: int, index: int | None
    ) -> tuple[SinglePassMHCRead, SinglePassMHCWrite]:
        self.validate_index(index)
        return SinglePassMHCRead(dim, self), SinglePassMHCWrite(dim, self)

    def build_final_read(self, *, dim: int) -> FinalSinglePassMHCRead:
        return FinalSinglePassMHCRead(dim, self)


class SinglePassMHCRead(
    MHCCoefficients,
    ResidualRead[SinglePassMHCState, SinglePassMHCWriteInput],
):
    def forward(
        self, state: SinglePassMHCState
    ) -> tuple[torch.Tensor, SinglePassMHCWriteInput]:
        pre, post, combination = self.predict_mixes(state.streams)
        x = self.impl.collapse(state.streams, state.incoming)
        return x, SinglePassMHCWriteInput(state.streams, post, combination, pre)


class SinglePassMHCWrite(
    MHCModule,
    ResidualWrite[SinglePassMHCState, SinglePassMHCWriteInput],
):
    def forward(
        self, write_input: SinglePassMHCWriteInput, x: torch.Tensor
    ) -> SinglePassMHCState:
        return SinglePassMHCState(
            self.impl.post(
                write_input.streams,
                x,
                write_input.post,
                write_input.combination,
            ),
            write_input.next_incoming,
        )


class FinalSinglePassMHCRead(MHCModule, FinalResidualRead[SinglePassMHCState]):
    def forward(self, state: SinglePassMHCState) -> torch.Tensor:
        return self.impl.collapse(state.streams, state.incoming)
