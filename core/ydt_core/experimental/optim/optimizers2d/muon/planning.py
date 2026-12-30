"""Pure planning for sequential Muon unit batches.

Optimizers form exchange groups from a UnitList before backend execution.
No tensors, collectives, streams, optimizer state, or parameter mutation occur here.
All offsets and sizes count elements, never bytes.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_MATRIX_NDIM = 2
_EXPERT_NDIM = 3


class PlannableUnit(Protocol):
    @property
    def param(self) -> object: ...
    @property
    def flat_start(self) -> int: ...
    @property
    def flat_end(self) -> int: ...
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def cost(self) -> int: ...


@dataclass
class Stage:
    """One sequential exchange batch; aligned arrays use stage-local positions."""

    stage_idx: int
    unit_indices: list[int]
    owner_ranks: list[int]
    chunk_shapes: list[tuple[int, ...]]
    chunk_shard_sizes: list[list[int]]
    local_offsets: list[int]
    local_sizes: list[int]
    gather_dst_offsets: list[int] | None
    scatter_dst_offsets: list[int] | None
    use_batched_buffer_copies: bool = True
    merge_transposed_ns_shapes: bool = True

    @property
    def num_units(self) -> int:
        return len(self.unit_indices)

    @property
    def peak_a2a_numel(self) -> int:
        return stage_peak_numel(self.owner_ranks, self.chunk_shard_sizes)


def ns_step_flops(shape: tuple[int, ...]) -> int:
    """The existing FastMuon NS cost heuristic, without ns_steps."""
    if len(shape) == _MATRIX_NDIM:
        m, n = shape
        return 2 * m * n * min(m, n) + min(m, n) ** 3
    if len(shape) == _EXPERT_NDIM:
        experts, m, n = shape
        return experts * (2 * m * n * min(m, n) + min(m, n) ** 3)
    return 0


def auto_chunks_per_moe(
    tensor_cost: int,
    *,
    target_per_rank: float,
    user_min: int,
    num_experts: int,
    granularity: int = 4,
) -> int:
    """Match baseline auto-slicing, including integer target and divisor rounding."""
    if num_experts < 1:
        raise ValueError("Expert count must be positive")
    if target_per_rank <= 0:
        raw = max(1, user_min)
    else:
        scaled_cost = int(tensor_cost) * max(1, granularity)
        min_needed = -(-scaled_cost // max(1, int(target_per_rank)))
        raw = max(user_min, min_needed)
    if raw <= 1:
        return 1
    if raw >= num_experts:
        return num_experts
    return next(d for d in range(raw, num_experts + 1) if num_experts % d == 0)


def expert_slices(
    shape: tuple[int, int, int], chunks_per_moe: int
) -> list[tuple[int, int, tuple[int, int, int]]]:
    """Contiguous whole-expert ranges; caller constructs mathematical units."""
    experts, m, n = shape
    if experts < 1 or m < 1 or n < 1:
        raise ValueError("Expert matrix dimensions must be positive")
    count = min(max(1, chunks_per_moe), experts)
    slices = []
    expert_offset = 0
    for chunk_idx in range(count):
        sub_experts = experts // count + (chunk_idx < experts % count)
        flat_start = expert_offset * m * n
        expert_offset += sub_experts
        slices.append((flat_start, expert_offset * m * n, (sub_experts, m, n)))
    return slices


def assign_lpt(
    units: Sequence[PlannableUnit], *, world_size: int, n_stages: int = 1
) -> tuple[list[list[int]], list[int], list[int]]:
    """Return stage indices, owners by original unit index, and total rank costs.

    n_stages retains the config meaning as a number of sequential batches.
    Stable ties and stage-local unit order match the previous FastMuon planner.
    Units themselves remain unchanged.
    """
    if world_size < 1:
        raise ValueError("world_size must be positive")
    n_stages = max(1, int(n_stages))
    n_bins = n_stages * world_size
    bins: list[list[int]] = [[] for _ in range(n_bins)]
    bin_costs = [0] * n_bins
    heap = [(0, b) for b in range(n_bins)]
    heapq.heapify(heap)
    order = sorted(range(len(units)), key=lambda i: units[i].cost, reverse=True)
    for unit_idx in order:
        cost, bin_idx = heapq.heappop(heap)
        bins[bin_idx].append(unit_idx)
        bin_costs[bin_idx] = cost + units[unit_idx].cost
        heapq.heappush(heap, (bin_costs[bin_idx], bin_idx))

    bin_order = sorted(range(n_bins), key=lambda b: bin_costs[b], reverse=True)
    stage_indices: list[list[int]] = [[] for _ in range(n_stages)]
    owner_ranks = [-1] * len(units)
    rank_costs = [0] * world_size
    for stage_idx in range(n_stages):
        stage_bins = bin_order[stage_idx * world_size : (stage_idx + 1) * world_size]
        ranks_by_load = sorted(range(world_size), key=lambda r: rank_costs[r])
        for stage_pos, rank in enumerate(ranks_by_load):
            bin_idx = stage_bins[stage_pos]
            for unit_idx in bins[bin_idx]:
                owner_ranks[unit_idx] = rank
                stage_indices[stage_idx].append(unit_idx)
            rank_costs[rank] += bin_costs[bin_idx]
    return stage_indices, owner_ranks, rank_costs


def chunk_shard_sizes(
    real_shard_sizes: Sequence[int], flat_start: int, flat_end: int
) -> list[int]:
    """Per-rank intersections of a half-open unit range."""
    if flat_end <= flat_start:
        return [0] * len(real_shard_sizes)
    result = []
    shard_start = 0
    for size in real_shard_sizes:
        shard_end = shard_start + size
        result.append(max(0, min(shard_end, flat_end) - max(shard_start, flat_start)))
        shard_start = shard_end
    return result


def local_chunk_offset_and_size(
    real_shard_sizes: Sequence[int], flat_start: int, flat_end: int, rank: int
) -> tuple[int, int]:
    """Offset is relative to the parent's local shard, not to the unit."""
    if flat_end <= flat_start or rank >= len(real_shard_sizes):
        return 0, 0
    if rank < 0:
        raise ValueError("rank must be nonnegative")
    shard_start = sum(real_shard_sizes[:rank])
    sub_start = max(shard_start, flat_start)
    sub_end = min(shard_start + real_shard_sizes[rank], flat_end)
    return (
        (sub_start - shard_start, sub_end - sub_start)
        if sub_end > sub_start
        else (0, 0)
    )


def gather_dst_offsets(
    owner_ranks: Sequence[int],
    sizes: Sequence[Sequence[int]],
    *,
    rank: int,
    world_size: int,
) -> list[int]:
    """Start of this sender's region in each remote destination recv buffer."""
    return [
        sum(sum(sizes[c][:rank]) for c, owner in enumerate(owner_ranks) if owner == dst)
        for dst in range(world_size)
    ]


def scatter_dst_offsets(
    owner_ranks: Sequence[int],
    sizes: Sequence[Sequence[int]],
    *,
    rank: int,
    world_size: int,
) -> list[int]:
    """Same remote-recv offsets for the reverse owner-to-shard exchange."""
    return [
        sum(sizes[c][dst] for c, owner in enumerate(owner_ranks) if owner < rank)
        for dst in range(world_size)
    ]


def stage_peak_numel(owner_ranks: Sequence[int], sizes: Sequence[Sequence[int]]) -> int:
    """Symmetric capacity covering gather and reverse scatter on every rank."""
    if not sizes:
        return 0
    world_size = len(sizes[0])
    send_totals = [0] * world_size
    recv_totals = [0] * world_size
    for owner, shard_sizes in zip(owner_ranks, sizes, strict=True):
        for src, size in enumerate(shard_sizes):
            send_totals[src] += size
        recv_totals[owner] += sum(shard_sizes)
    return max(*send_totals, *recv_totals)


def build_plan(
    units: Sequence[PlannableUnit],
    shard_sizes_by_param: Mapping[object, Sequence[int]],
    *,
    rank: int,
    world_size: int,
    n_stages: int = 1,
    balanced: bool = True,
    use_batched_buffer_copies: bool = True,
    merge_transposed_ns_shapes: bool = True,
) -> list[Stage]:
    """Build rank-local metadata from an identical global unit list on all ranks."""
    if not 0 <= rank < world_size:
        raise ValueError("rank must be within world_size")
    if not units:
        return []
    if balanced:
        stage_indices, owners, _ = assign_lpt(
            units, world_size=world_size, n_stages=n_stages
        )
    else:
        order = sorted(
            range(len(units)),
            key=lambda i: units[i].flat_end - units[i].flat_start,
            reverse=True,
        )
        stage_indices = [
            order[i : i + world_size] for i in range(0, len(order), world_size)
        ]
        owners = [-1] * len(units)
        for indices in stage_indices:
            for owner, unit_idx in enumerate(indices):
                owners[unit_idx] = owner
    stages = []
    for stage_idx, indices in enumerate(stage_indices):
        sizes = []
        local_offsets = []
        local_sizes = []
        shapes = []
        for unit_idx in indices:
            unit = units[unit_idx]
            real_sizes = shard_sizes_by_param[unit.param]
            if len(real_sizes) != world_size or any(size < 0 for size in real_sizes):
                raise ValueError("Parent shard sizes must cover every rank")
            if not 0 <= unit.flat_start <= unit.flat_end <= sum(real_sizes):
                raise ValueError("Unit range must be within the parent")
            unit_sizes = chunk_shard_sizes(real_sizes, unit.flat_start, unit.flat_end)
            if sum(unit_sizes) != math.prod(unit.shape):
                raise ValueError("Unit shape must match its physical exchange range")
            offset, size = local_chunk_offset_and_size(
                real_sizes, unit.flat_start, unit.flat_end, rank
            )
            sizes.append(unit_sizes)
            local_offsets.append(offset)
            local_sizes.append(size)
            shapes.append(unit.shape)
        stage_owners = [owners[i] for i in indices]
        stages.append(
            Stage(
                stage_idx=stage_idx,
                use_batched_buffer_copies=use_batched_buffer_copies,
                merge_transposed_ns_shapes=merge_transposed_ns_shapes,
                unit_indices=indices,
                owner_ranks=stage_owners,
                chunk_shapes=shapes,
                chunk_shard_sizes=sizes,
                local_offsets=local_offsets,
                local_sizes=local_sizes,
                gather_dst_offsets=(
                    gather_dst_offsets(
                        stage_owners, sizes, rank=rank, world_size=world_size
                    )
                    if indices
                    else None
                ),
                scatter_dst_offsets=(
                    scatter_dst_offsets(
                        stage_owners, sizes, rank=rank, world_size=world_size
                    )
                    if indices
                    else None
                ),
            )
        )
    return stages


def required_a2a_numel(stages: Sequence[Stage]) -> int:
    """Preallocate once before exchange; empty plans need no communication storage."""
    return max((stage.peak_a2a_numel for stage in stages), default=0)
