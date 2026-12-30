import abc
from collections.abc import Sequence
from typing import Any, Self

import torch

from ydt_core.compile import CompileConfig
from ydt_core.hf_format import HFFormat
from ydt_core.nn import flops
from ydt_core.nn.modules import ModuleBase


class ResidualModuleBase(ModuleBase, abc.ABC):
    def apply_compile(self, config: CompileConfig) -> Self:
        assert not config.enable, (
            "Residual compilation is supported only for Gated residuals"
        )
        return self

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {}

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {}

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> tuple[str, ...]:
        return ()

    def hf_fqn_to_shard_dim_mapping(
        self,
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, int]:
        return {}


class ResidualRead[ReadInputT, WriteInputT](ResidualModuleBase):
    @abc.abstractmethod
    def forward(
        self,
        read_input: ReadInputT,
        /,
    ) -> tuple[torch.Tensor, WriteInputT]: ...


class FinalResidualRead[ReadInputT](ResidualModuleBase):
    @abc.abstractmethod
    def forward(self, read_input: ReadInputT, /) -> torch.Tensor: ...


class ResidualWrite[ReadInputT, WriteInputT](ResidualModuleBase):
    @abc.abstractmethod
    def forward(
        self,
        write_input: WriteInputT,
        x: torch.Tensor,
    ) -> ReadInputT: ...


class ResidualConfigBase[ReadInputT, WriteInputT](abc.ABC):
    def build_initial_state(self) -> torch.nn.Module | None:
        return None

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        dim: int,
        num_sublayers: int,
        include_final_read: bool = True,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        raise NotImplementedError(f"{type(self).__name__} has no batch FLOP formula")

    @abc.abstractmethod
    def build(
        self, *, dim: int, index: int | None
    ) -> tuple[
        ResidualRead[Any, WriteInputT], ResidualWrite[ReadInputT, WriteInputT]
    ]: ...

    @abc.abstractmethod
    def build_final_read(self, *, dim: int) -> FinalResidualRead[ReadInputT]: ...
