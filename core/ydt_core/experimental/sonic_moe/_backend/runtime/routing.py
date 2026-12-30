# ruff: noqa: TC002

"""Routing state shared by Sonic expert dispatch, execution and combining."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch

if TYPE_CHECKING:
    from .expert_parallel import _BackwardWeightLayouts


class SonicRoutingMetadata(NamedTuple):
    x_gather_idx: torch.Tensor
    cu_seqlens: torch.Tensor
    padded_gather_idx: torch.Tensor
    padded_grouped_idx: torch.Tensor
    total_padded_m: int
    num_tokens: int
    combine_inverse_offsets: torch.Tensor
    combine_scores: torch.Tensor
    backward_weight_layouts: _BackwardWeightLayouts
    num_dropped_tokens: torch.Tensor | None = None
