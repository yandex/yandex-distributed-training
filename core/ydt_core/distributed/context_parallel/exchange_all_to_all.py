"""Document-prefix exchange plans for equal contiguous context shards."""

from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from typing import cast

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed._functional_collectives import (
    all_to_all_single_autograd,
    wait_tensor,
)

from ydt_core.data.batch import SequenceData


@dataclass(frozen=True)
class ExchangeA2APlan:
    local_tokens: int
    prefix_start: int
    query_offset: int
    first_doc: int
    send_ranges: tuple[tuple[int, int], ...]
    recv_sizes: tuple[int, ...]
    sequence_data: SequenceData


@lru_cache(maxsize=8)
def _build_plan(
    offsets: tuple[int, ...],
    local_tokens: int,
    rank: int,
    world_size: int,
    lengths_tensor: torch.Tensor,
    offsets_tensor: torch.Tensor,
    lengths_cpu: torch.Tensor,
    offsets_cpu: torch.Tensor,
    max_length: int,
) -> ExchangeA2APlan:
    if local_tokens <= 0 or not 0 <= rank < world_size:
        raise ValueError("A2A CP requires nonempty shards and a valid rank")
    if (
        not offsets
        or offsets[0] != 0
        or offsets[-1] != local_tokens * world_size
        or any(right < left for left, right in pairwise(offsets))
    ):
        raise ValueError("A2A CP offsets must partition equal contiguous token shards")

    start = rank * local_tokens
    end = start + local_tokens
    first_doc = bisect_right(offsets, start) - 1
    last_doc = bisect_right(offsets, end - 1) - 1
    prefix_start = offsets[first_doc]

    first_rank = prefix_start // local_tokens
    last_rank = (offsets[last_doc + 1] - 1) // local_tokens
    recv_sizes = [0] * world_size
    for peer in range(first_rank, rank + 1):
        recv_sizes[peer] = (peer + 1) * local_tokens - max(
            peer * local_tokens, prefix_start
        )

    send_ranges = [(0, 0)] * world_size
    send_ranges[rank] = (0, local_tokens)
    send_start = max(0, offsets[last_doc] - start)
    for peer in range(rank + 1, last_rank + 1):
        send_ranges[peer] = (send_start, local_tokens)

    sequence_data = SequenceData(
        lengths=lengths_tensor,
        offsets=offsets_tensor,
        max_length=max_length,
        lengths_cpu=lengths_cpu,
        offsets_cpu=offsets_cpu,
    ).slice(prefix_start, end)
    return ExchangeA2APlan(
        local_tokens=local_tokens,
        prefix_start=prefix_start,
        query_offset=start - prefix_start,
        first_doc=first_doc,
        send_ranges=tuple(send_ranges),
        recv_sizes=tuple(recv_sizes),
        sequence_data=sequence_data,
    )


@torch.compiler.disable()  # type: ignore[misc, no-untyped-call]
def plan_a2a(
    sequence_data: SequenceData,
    local_tokens: int,
    group: dist.ProcessGroup,
) -> ExchangeA2APlan:
    return _build_plan(
        tuple(sequence_data.offsets_cpu.tolist()),
        local_tokens,
        group.rank(),
        group.size(),
        sequence_data.lengths,
        sequence_data.offsets,
        sequence_data.lengths_cpu,
        sequence_data.offsets_cpu,
        sequence_data.max_length,
    )


def exchange_a2a(
    tensors: list[Tensor], plan: ExchangeA2APlan, group: dist.ProcessGroup
) -> list[Tensor]:
    if any(tensor.shape[0] != plan.local_tokens for tensor in tensors):
        raise ValueError("A2A CP input must match the planned local token count")
    recv_counts = list(plan.recv_sizes)
    send_counts = [end - start for start, end in plan.send_ranges]
    exchanged = []
    for tensor in tensors:
        # The self slice keeps every rank in backward; cat sums repeated slice gradients.
        send = torch.cat([tensor[start:end] for start, end in plan.send_ranges])
        exchanged.append(
            all_to_all_single_autograd(send, recv_counts, send_counts, group)
        )
    if torch.compiler.is_compiling():
        return exchanged
    return [cast("Tensor", wait_tensor(tensor)) for tensor in exchanged]  # type: ignore[no-untyped-call]
