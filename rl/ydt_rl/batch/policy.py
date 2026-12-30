from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Self

import torch

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True)
class PolicyBatch:
    input_ids: torch.Tensor
    position_ids: torch.Tensor
    offsets: torch.Tensor
    multi_modal_inputs: tuple[dict[str, Any] | None, ...] | None = None
    routed_expert_ids: torch.Tensor | None = None
    replay_token_mask: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.input_ids.ndim != 1 or self.position_ids.shape not in (
            self.input_ids.shape,
            (*self.input_ids.shape, 3),
        ):
            raise ValueError("PolicyBatch requires flat tokens and matching scalar or MRoPE positions")
        if self.offsets.ndim != 1 or self.offsets.numel() < 2:
            raise ValueError("PolicyBatch requires at least one sequence")
        if self.offsets.dtype not in (torch.int32, torch.int64):
            raise ValueError("Sequence offsets must be integer tensors")
        if self.offsets[0] != 0 or self.offsets[-1] != self.input_ids.numel():
            raise ValueError("Offsets must cover every input token exactly")
        if (self.offsets.diff() <= 0).any():
            raise ValueError("Packed sequences must be nonempty")
        if not (self.input_ids.device == self.position_ids.device == self.offsets.device):
            raise ValueError("Tokens, positions and offsets must be on the same device")
        if self.multi_modal_inputs is not None and len(self.multi_modal_inputs) != self.batch_size:
            raise ValueError("Image payloads must match packed sequences")
        if (self.routed_expert_ids is None) != (self.replay_token_mask is None):
            raise ValueError("routed_expert_ids and replay_token_mask must be provided together")
        for values in (self.routed_expert_ids, self.replay_token_mask):
            if values is not None and (values.ndim == 0 or values.shape[0] != self.input_ids.numel()):
                raise ValueError("Routing data must cover every packed token")

    @property
    def batch_size(self) -> int:
        return self.offsets.numel() - 1

    @property
    def output_lengths(self) -> torch.Tensor:
        return self.offsets.diff()

    def select(self, sample_indices: Sequence[int] | torch.Tensor) -> Self:
        indices = (
            sample_indices.tolist() if isinstance(sample_indices, torch.Tensor) else list(sample_indices)
        )
        offsets = self.offsets.tolist()
        lengths = self.offsets.new_tensor([offsets[index + 1] - offsets[index] for index in indices])

        def select_tokens(values: torch.Tensor | None) -> torch.Tensor | None:
            if values is None:
                return None
            return torch.cat([values[offsets[index] : offsets[index + 1]] for index in indices])

        input_ids = select_tokens(self.input_ids)
        position_ids = select_tokens(self.position_ids)
        assert input_ids is not None and position_ids is not None
        return replace(
            self,
            input_ids=input_ids,
            position_ids=position_ids,
            offsets=torch.nn.functional.pad(lengths.cumsum(0), (1, 0)),
            multi_modal_inputs=(
                tuple(self.multi_modal_inputs[index] for index in indices)
                if self.multi_modal_inputs is not None
                else None
            ),
            routed_expert_ids=select_tokens(self.routed_expert_ids),
            replay_token_mask=select_tokens(self.replay_token_mask),
        )
