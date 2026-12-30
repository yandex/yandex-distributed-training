from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from ydt_core.data.batch import LMBatch, SequenceData

if TYPE_CHECKING:
    from ydt_rl.batch.policy import PolicyBatch


def build_lm_batch(batch: PolicyBatch, *, router_replay: bool) -> LMBatch:
    if router_replay and (batch.routed_expert_ids is None or batch.replay_token_mask is None):
        raise ValueError("R3 requires routed_expert_ids and replay_token_mask")
    labels = batch.input_ids.roll(-1)
    # Terminal logits have no next token in the sequence; consumers must mask them.
    terminal = batch.offsets[1:].long() - 1
    labels[terminal] = batch.input_ids[terminal]
    lengths = batch.offsets.diff().to(torch.int32)
    return LMBatch(
        input_ids=batch.input_ids,
        position_indices=batch.position_ids,
        max_position_idx=int(batch.position_ids.max().item()),
        sequence_data=SequenceData.from_lengths(lengths),
        sample_indices=list(range(batch.batch_size)),
        sample_sizes=lengths.tolist(),
        size=batch.input_ids.numel(),
        padding_size=0,
        masked_target_size=batch.input_ids.numel() - batch.batch_size,
        labels=labels,
        routed_expert_ids=batch.routed_expert_ids if router_replay else None,
        replay_token_mask=batch.replay_token_mask if router_replay else None,
    )


@dataclass(frozen=True)
class LanguageModelBatchBuilder:
    is_mrope: bool
    router_replay: bool = False

    def build(self, batch: PolicyBatch) -> LMBatch:
        if batch.multi_modal_inputs is not None and any(batch.multi_modal_inputs):
            raise ValueError("Text models cannot consume image payloads")
        model_batch = build_lm_batch(batch, router_replay=self.router_replay)
        positions = batch.position_ids
        if self.is_mrope and positions.ndim == 1:
            model_batch.position_indices = positions.unsqueeze(-1).expand(-1, 3)
        elif not self.is_mrope and positions.ndim == 2:
            if not torch.equal(positions, positions[:, :1].expand_as(positions)):
                raise ValueError("Text model requires equal position channels")
            model_batch.position_indices = positions[:, 0]
        return model_batch
