from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import torch

if TYPE_CHECKING:
    from ydt_core.data.batch import LMBatchBase
    from ydt_core.data.sample import LMSample

    from ydt_rl.batch.policy import PolicyBatch


class LMBatchBuilder(Protocol):
    def build(self, batch: PolicyBatch) -> LMBatchBase[LMSample]: ...


def shard_batch[BatchT: LMBatchBase[LMSample]](
    batch: BatchT,
    cp_degree: int,
    cp_rank: int,
    ep_group: torch.distributed.ProcessGroup | None,
) -> BatchT:
    # EP ranks need equal full batch sizes before CP selects each rank's token slice.
    if ep_group is not None:
        max_tokens = torch.tensor(batch.padded_size, dtype=torch.int64, device=batch.input_ids.device)
        torch.distributed.all_reduce(max_tokens, op=torch.distributed.ReduceOp.MAX, group=ep_group)
        batch = batch.pad(int(max_tokens.item()))
    if cp_degree > 1:
        padded_size = (batch.padded_size + cp_degree - 1) // cp_degree * cp_degree
        if padded_size != batch.padded_size:
            batch = batch.pad(padded_size)
        batch = batch.cp_split(cp_degree)[cp_rank]
    return batch.to(batch.input_ids.device, non_blocking=True)
