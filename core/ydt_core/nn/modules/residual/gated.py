from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar, NamedTuple

import attrs
import torch
import torch.nn.functional as functional

from ydt_core.compile import CompileConfig, CompiledModuleBase
from ydt_core.hf_format import HFFormat
from ydt_core.logging import log_once
from ydt_core.nn import flops
from ydt_core.nn.modules.norm import GroupedRMSNormConfig

from ._base import (
    FinalResidualRead,
    ResidualConfigBase,
    ResidualModuleBase,
    ResidualRead,
    ResidualWrite,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


class GatedResidualWriteInput(NamedTuple):
    state: torch.Tensor
    injection_weights: torch.Tensor


@attrs.define(frozen=True, slots=True)
class GatedResidualConfig(ResidualConfigBase[torch.Tensor, GatedResidualWriteInput]):
    type: ClassVar = "Gated"

    num_streams: int = attrs.field(default=4, validator=attrs.validators.gt(1))
    low_rank_dim: int = attrs.field(default=320, validator=attrs.validators.gt(0))
    rms_norm_eps: float = attrs.field(default=1e-6, validator=attrs.validators.gt(0))
    initializer_std: float = attrs.field(default=0.02, validator=attrs.validators.gt(0))

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        dim: int,
        num_sublayers: int,
        include_final_read: bool = True,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        """Each reader uses W->P and R->W linears: 6NW(P+R) forward+backward.

        N=tokens, W=num_streams*dim, R=low_rank_dim, P=8*ceil((R+num_streams)/8).
        The optional final reader adds 12NWR; MFU uses P=R+num_streams.
        FP32 stream-weighted dots add 6NW per reader to canonical MFU only.
        """
        rows = sum(sequence_lengths)
        width = self.num_streams * dim
        rank = self.low_rank_dim
        padded_rank = (rank + self.num_streams + 7) // 8 * 8
        read = flops.linear(rows, width, padded_rank, precision=precision)
        read += flops.linear(rows, rank, width, precision=precision)
        read = replace(
            read,
            model=flops.PrecisionFlops(
                bf16=6 * rows * width * (2 * rank + self.num_streams)
            ),
        )
        total = num_sublayers * read
        if include_final_read:
            total += flops.linear(rows, width, rank, precision=precision)
            total += flops.linear(rows, rank, width, precision=precision)
        total += flops.FlopCount(
            model=flops.PrecisionFlops(
                bf16=3
                * flops.gemm(rows * dim, 1, self.num_streams)
                * (num_sublayers + int(include_final_read))
            ),
        )
        return total

    def build(
        self, *, dim: int, index: int | None
    ) -> tuple[GatedResidualRead, GatedResidualWrite]:
        if index is not None and index < 0:
            raise ValueError(f"Gated residual index must be non-negative; got {index}")
        reader = InitialGatedResidualRead if index == 0 else GatedResidualRead
        return reader(dim, self), GatedResidualWrite(dim)

    def build_final_read(self, *, dim: int) -> FinalGatedResidualRead:
        return FinalGatedResidualRead(dim, self)


class GatedResidualReadBase(CompiledModuleBase[CompileConfig], ResidualModuleBase):
    _hf_prefix: ClassVar[str]

    def __init__(
        self,
        dim: int,
        config: GatedResidualConfig,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.config = config
        self._hf_mapping = {
            f"{self._hf_prefix}{hf}": (local, transpose)
            for hf, local, transpose in (
                ("hc_norm.weight", "norm.weight", False),
                ("input_mix_weight_down.weight", "read_gate_down_weight", True),
                ("input_mix_weight_up.weight", "read_gate_up_weight", False),
            )
        }
        width = config.num_streams * dim
        self.norm = GroupedRMSNormConfig(
            dim=dim,
            num_branches=config.num_streams,
            eps=config.rms_norm_eps,
            zero_centered=True,
        ).build_module()
        self.read_gate_down_weight = torch.nn.Parameter(
            torch.empty(width, config.low_rank_dim)
        )
        self.read_gate_up_weight = torch.nn.Parameter(
            torch.empty(width, config.low_rank_dim)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for parameter in self.parameters(recurse=False):
            torch.nn.init.normal_(parameter, std=self.config.initializer_std)

    def _warn_if_eager(self) -> None:
        if not torch.compiler.is_compiling():
            log_once(
                logging.WARNING,
                "Eager gated residuals are intended only for testing. "
                "Enable GR compilation for training to reduce latency and memory usage "
                "(transformer.block.residual.enable=True and "
                "transformer.final_residual.enable=True).",
            )

    def _normalize(self, state: torch.Tensor) -> torch.Tensor:
        if state.shape[-1] != self.config.num_streams * self.dim:
            raise ValueError(
                f"Gated residual state must have {self.config.num_streams * self.dim} "
                f"channels (num_streams * dim); got {state.shape[-1]}"
            )
        # Keep pointwise math in FP32 across eager and compiled execution.
        return self.norm(state.float())

    def _compute_read_gates(
        self, scaled: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        low_rank = functional.silu(scaled).to(dtype)
        logits = functional.linear(low_rank, self.read_gate_up_weight)
        return torch.sigmoid(logits.float())

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, torch.Tensor]:
        converted = {
            local: state_dict[hf].mT.contiguous() if transpose else state_dict[hf]
            for hf, (local, transpose) in self._hf_mapping.items()
            if hf in state_dict
        }

        if "norm.weight" in converted:
            converted["norm.weight"] = converted["norm.weight"].reshape(
                self.norm.weight.shape
            )
        return converted

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, torch.Tensor]:
        converted = {
            hf: state_dict[local].mT.contiguous() if transpose else state_dict[local]
            for hf, (local, transpose) in self._hf_mapping.items()
            if local in state_dict
        }

        norm_key = f"{self._hf_prefix}hc_norm.weight"
        if norm_key in converted:
            converted[norm_key] = converted[norm_key].flatten()
        return converted

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> tuple[str, ...]:
        return tuple(self._hf_mapping)

    def hf_fqn_to_shard_dim_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        return {hf: int(transpose) for hf, (_, transpose) in self._hf_mapping.items()}


class GatedResidualRead(
    GatedResidualReadBase, ResidualRead[torch.Tensor, GatedResidualWriteInput]
):
    _hf_prefix: ClassVar = "hyper_connection."

    def __init__(self, dim: int, config: GatedResidualConfig) -> None:
        super().__init__(dim, config)
        self.write_gate_weight = torch.nn.Parameter(
            torch.empty(config.num_streams * dim, config.num_streams)
        )
        torch.nn.init.normal_(self.write_gate_weight, std=config.initializer_std)
        self._hf_mapping[f"{self._hf_prefix}block_inject_weight.weight"] = (
            "write_gate_weight",
            True,
        )

    def _compute_write_gates(
        self, scaled: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        return (2 * torch.sigmoid(scaled)).to(dtype)

    def forward(
        self, state: torch.Tensor
    ) -> tuple[torch.Tensor, GatedResidualWriteInput]:
        self._warn_if_eager()
        normalized = self._normalize(state)
        projection_weight = torch.cat(
            (self.read_gate_down_weight, self.write_gate_weight), dim=-1
        )
        projection_weight = functional.pad(
            projection_weight, (0, -projection_weight.shape[-1] % 8)
        )
        projected = normalized.to(state.dtype) @ projection_weight
        scaled = projected.float() / self.config.num_streams
        read_gate_input = scaled[..., : self.config.low_rank_dim]
        write_gate_input = scaled[
            ...,
            self.config.low_rank_dim : self.config.low_rank_dim
            + self.config.num_streams,
        ]
        read_gates = self._compute_read_gates(read_gate_input, projected.dtype)
        x = (
            (read_gates * normalized)
            .reshape(*normalized.shape[:-1], self.config.num_streams, self.dim)
            .mean(-2)
            .to(state.dtype)
        )
        write_gates = self._compute_write_gates(write_gate_input, projected.dtype)
        return x, GatedResidualWriteInput(state=state, injection_weights=write_gates)


class FinalGatedResidualRead(GatedResidualReadBase, FinalResidualRead[torch.Tensor]):
    _hf_prefix: ClassVar = "hyper_connection_mixer."

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        self._warn_if_eager()
        normalized = self._normalize(state)
        projected = normalized.to(state.dtype) @ self.read_gate_down_weight
        scaled = projected.float() / self.config.num_streams
        read_gates = self._compute_read_gates(scaled, projected.dtype)
        x = (
            (read_gates * normalized)
            .reshape(*normalized.shape[:-1], self.config.num_streams, self.dim)
            .mean(-2)
            .to(state.dtype)
        )
        return x


class InitialGatedResidualRead(GatedResidualRead):
    def forward(
        self, embedding: torch.Tensor
    ) -> tuple[torch.Tensor, GatedResidualWriteInput]:
        if embedding.shape[-1] != self.dim:
            raise ValueError(
                f"Initial gated residual read requires {self.dim} embedding channels; "
                f"got {embedding.shape[-1]}"
            )
        return super().forward(torch.cat([embedding] * self.config.num_streams, dim=-1))


class GatedResidualWrite(
    CompiledModuleBase[CompileConfig],
    ResidualWrite[torch.Tensor, GatedResidualWriteInput],
):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(
        self, write_input: GatedResidualWriteInput, x: torch.Tensor
    ) -> torch.Tensor:
        state = write_input.state
        write_gates = write_input.injection_weights
        if x.shape[-1] != self.dim:
            raise ValueError(
                f"Gated residual write requires {self.dim} output channels; "
                f"got {x.shape[-1]}"
            )
        return torch.addcmul(
            torch.unflatten(state, dim=-1, sizes=(-1, self.dim)),
            write_gates.unsqueeze(-1),
            x.unsqueeze(-2),
        ).flatten(-2)
