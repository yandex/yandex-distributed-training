"""Attention Residuals modules following arXiv:2603.15031."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, NamedTuple, cast

import attrs
import torch
import tyro

from ydt_core.hf_format import HFFormat
from ydt_core.nn import flops

from ._attnres_kernel import fused_attnres
from ._base import (
    FinalResidualRead,
    ResidualConfigBase,
    ResidualModuleBase,
    ResidualRead,
    ResidualWrite,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


class AttentionResidualState(NamedTuple):
    sources: tuple[torch.Tensor, ...]
    partial_sum: torch.Tensor | None


@attrs.define(frozen=True, slots=True)
class AttentionResidualConfig(
    ResidualConfigBase[AttentionResidualState, AttentionResidualState]
):
    type: ClassVar = "AttnRes"

    block_size: int = attrs.field(default=tyro.MISSING)
    """Number of sublayer outputs per AttnRes block; 1 gives full AttnRes."""

    rms_norm_eps: float = 1e-6
    learnable_rms_norm: bool = True
    preserve_dtype_params: ClassVar[tuple[str, ...]] = ("query", "rms_norm_weight")
    checkpoint_level: int = attrs.field(
        default=1, validator=attrs.validators.in_((0, 1))
    )

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        dim: int,
        num_sublayers: int,
        include_final_read: bool = True,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        """QK.T/PV cost 4NKD forward and 8NKD backward per read (N tokens, K sources).

        D=dim; level1 replays PV (+2NKD), while saved logits avoid QK replay.
        K=1+ceil(i/block_size); initial read is identity, final read is optional.
        MFU excludes replay.
        """
        rows = sum(sequence_lengths)
        last_read = num_sublayers if include_final_read else max(num_sublayers - 1, 0)
        blocks, tail = divmod(last_read, self.block_size)
        sources = (
            2 * last_read + self.block_size * blocks * (blocks - 1) // 2 + blocks * tail
        )
        if num_sublayers == 0 and include_final_read:
            sources = 1
        product = flops.gemm(rows, 1, dim, batches=sources)
        return flops.FlopCount.at_precision(
            2 * product,
            (4 + self.checkpoint_level) * product,
            flops.DEFAULT_PRECISION,
            model_flops=6 * product,
        )

    @block_size.validator
    def validate_block_size(self, attribute: attrs.Attribute[int], value: int) -> None:
        if value is tyro.MISSING:
            raise ValueError("AttnRes requires block_size")
        if value <= 0:
            raise ValueError("block_size must be positive")

    def build(
        self, *, dim: int, index: int | None
    ) -> tuple[
        InitialAttentionResidualRead | AttentionResidualRead,
        AttentionResidualWrite,
    ]:
        if index is None:
            raise ValueError("Attention residuals require an explicit block index")
        if index < 0:
            raise ValueError("residual index must be non-negative")
        read = (
            InitialAttentionResidualRead()
            if index == 0
            else AttentionResidualRead(dim, self)
        )
        return read, AttentionResidualWrite(
            end_block=(index + 1) % self.block_size == 0
        )

    def build_final_read(self, *, dim: int) -> FinalAttentionResidualRead:
        return FinalAttentionResidualRead(dim, self)


class InitialAttentionResidualRead(
    ResidualRead[torch.Tensor, AttentionResidualState],
):
    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, AttentionResidualState]:
        return x, AttentionResidualState(sources=(x,), partial_sum=None)


class AttentionResidualReadBase(ResidualModuleBase):
    _hf_prefix: ClassVar[str] = ""

    def __init__(
        self,
        dim: int,
        config: AttentionResidualConfig,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.config = config
        self._hf_fqn_to_local_fqn = {
            f"{self._hf_prefix}res_proj.weight": "query",
            **(
                {f"{self._hf_prefix}res_norm_weight": "rms_norm_weight"}
                if config.learnable_rms_norm
                else {}
            ),
        }
        self.query = torch.nn.Parameter(torch.zeros(dim))
        if config.learnable_rms_norm:
            self.rms_norm_weight = torch.nn.Parameter(torch.ones(dim))

    def reset_parameters(self) -> None:
        torch.nn.init.zeros_(self.query)
        if self.config.learnable_rms_norm:
            torch.nn.init.ones_(self.rms_norm_weight)

    def init_weights(self) -> None:
        self.reset_parameters()

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, torch.Tensor]:
        converted = {
            target: state_dict[source]
            for source, target in self._hf_fqn_to_local_fqn.items()
            if source in state_dict
        }
        if "query" in converted:
            query = converted["query"]
            if query.shape == (1, self.dim):
                converted["query"] = query.squeeze(0)
            elif query.shape != (self.dim,):
                raise ValueError(
                    f"Expected AttnRes query shape {(1, self.dim)} or "
                    f"{(self.dim,)}, got {tuple(query.shape)}"
                )
        return converted

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, torch.Tensor]:
        if "query" in state_dict:
            query = state_dict["query"]
            if query.shape != (self.dim,):
                raise ValueError(
                    f"Expected AttnRes query shape {(self.dim,)}, "
                    f"got {tuple(query.shape)}"
                )
        return {
            source: state_dict[target].unsqueeze(0)
            if target == "query"
            else state_dict[target]
            for source, target in self._hf_fqn_to_local_fqn.items()
            if target in state_dict
        }

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> tuple[str, ...]:
        return tuple(self._hf_fqn_to_local_fqn)

    def hf_fqn_to_shard_dim_mapping(
        self,
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, int]:
        return {
            fqn: 1 if fqn.endswith("res_proj.weight") else 0
            for fqn in self.hf_fqns(hf_format=hf_format)
        }


class AttentionResidualRead(
    AttentionResidualReadBase,
    ResidualRead[AttentionResidualState, AttentionResidualState],
):
    def forward(
        self,
        read_input: AttentionResidualState,
    ) -> tuple[torch.Tensor, AttentionResidualState]:
        sources = read_input.sources
        if read_input.partial_sum is not None:
            sources = (*sources, read_input.partial_sum)
        assert sources[0].is_cuda, "Attention residuals require CUDA tensors"
        x = cast(
            "torch.Tensor",
            fused_attnres(
                self.query,
                sources,
                self.rms_norm_weight if self.config.learnable_rms_norm else None,
                rms_eps=self.config.rms_norm_eps,
                scale=1.0,
                checkpoint_level=self.config.checkpoint_level,
            ),
        )
        return x, read_input


class FinalAttentionResidualRead(
    AttentionResidualReadBase, FinalResidualRead[AttentionResidualState]
):
    _hf_prefix: ClassVar = "attnres_final."

    def forward(self, read_input: AttentionResidualState) -> torch.Tensor:
        sources = read_input.sources
        if read_input.partial_sum is not None:
            sources = (*sources, read_input.partial_sum)
        assert sources[0].is_cuda, "Attention residuals require CUDA tensors"
        return cast(
            "torch.Tensor",
            fused_attnres(
                self.query,
                sources,
                self.rms_norm_weight if self.config.learnable_rms_norm else None,
                rms_eps=self.config.rms_norm_eps,
                scale=1.0,
                checkpoint_level=self.config.checkpoint_level,
            ),
        )


class AttentionResidualWrite(
    ResidualWrite[AttentionResidualState, AttentionResidualState],
):
    def __init__(self, *, end_block: bool) -> None:
        super().__init__()
        self.end_block = end_block

    def forward(
        self,
        write_input: AttentionResidualState,
        x: torch.Tensor,
    ) -> AttentionResidualState:
        partial = x if write_input.partial_sum is None else write_input.partial_sum + x
        if self.end_block:
            return AttentionResidualState(
                sources=(*write_input.sources, partial), partial_sum=None
            )
        return AttentionResidualState(sources=write_input.sources, partial_sum=partial)
