from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from ydt_rl.batch.seqlen_balancing import calculate_workload, karmarkar_karp

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ydt_rl.batch.policy import PolicyBatch
    from ydt_rl.config import MicrobatchConfig
    from ydt_rl.contracts import LossBatch


@dataclass(frozen=True)
class PolicyBatchPartition:
    batches: tuple[PolicyBatch, ...]
    sample_indices: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if len(self.batches) != len(self.sample_indices):
            raise ValueError("batches and sample_indices must have the same length")
        flat = [idx for group in self.sample_indices for idx in group]
        if sorted(flat) != list(range(len(flat))):
            raise ValueError("sample_indices must be a permutation of the batch")

    def restore_order(self, values: torch.Tensor) -> torch.Tensor:
        lengths = [int(length) for batch in self.batches for length in batch.output_lengths.tolist()]
        parts = torch.split(values, lengths)
        ordered = sorted(
            zip((idx for group in self.sample_indices for idx in group), parts, strict=True),
            key=lambda item: item[0],
        )
        return torch.cat([part for _, part in ordered])


@dataclass(frozen=True)
class ActorUpdateInput:
    policy_batch: PolicyBatch
    loss_batch: LossBatch


def build_actor_update_inputs(
    partition: PolicyBatchPartition,
    loss_batch: LossBatch,
) -> tuple[ActorUpdateInput, ...]:
    planned_batch_size = sum(len(group) for group in partition.sample_indices)
    if loss_batch.batch_size != planned_batch_size:
        raise ValueError(f"loss batch size {loss_batch.batch_size} != policy batch size {planned_batch_size}")

    inputs: list[ActorUpdateInput] = []
    for policy_batch, sample_indices in zip(partition.batches, partition.sample_indices, strict=True):
        if policy_batch.batch_size != len(sample_indices):
            raise ValueError(
                f"policy partition size {policy_batch.batch_size} != sample index count {len(sample_indices)}"
            )
        inputs.append(
            ActorUpdateInput(
                policy_batch=policy_batch,
                loss_batch=loss_batch.select(sample_indices),
            )
        )
    return tuple(inputs)


def partition_policy_batch(
    batch: PolicyBatch,
    policy: MicrobatchConfig,
    *,
    data_parallel_group: torch.distributed.ProcessGroup | None = None,
) -> PolicyBatchPartition:
    if policy.max_samples is not None:
        return _split_fixed(batch, policy.max_samples)
    assert policy.max_tokens is not None
    return _split_dynamic(batch, policy.max_tokens, data_parallel_group=data_parallel_group)


def _split_fixed(batch: PolicyBatch, max_samples: int) -> PolicyBatchPartition:
    batches: list[PolicyBatch] = []
    indices: list[tuple[int, ...]] = []
    for start in range(0, batch.batch_size, max_samples):
        group = tuple(range(start, min(start + max_samples, batch.batch_size)))
        indices.append(group)
        batches.append(batch.select(list(group)))
    return PolicyBatchPartition(batches=tuple(batches), sample_indices=tuple(indices))


def _split_dynamic(
    batch: PolicyBatch,
    max_tokens: int,
    *,
    data_parallel_group: torch.distributed.ProcessGroup | None,
) -> PolicyBatchPartition:
    token_counts = batch.offsets.diff().tolist()
    sample_indices = partition_by_token_limit(token_counts, max_tokens)

    if data_parallel_group is not None:
        count = torch.tensor(len(sample_indices), dtype=torch.int64, device=batch.input_ids.device)
        torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.MAX, group=data_parallel_group)
        sample_indices = partition_by_token_limit(
            token_counts,
            max_tokens,
            target_partition_count=int(count.item()),
        )

    batches = tuple(batch.select(list(group)) for group in sample_indices)
    return PolicyBatchPartition(batches=batches, sample_indices=sample_indices)


def partition_by_token_limit(
    token_counts: Sequence[int],
    max_tokens: int,
    *,
    target_partition_count: int | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Partition sample indices under a per-partition token limit.

    First-fit decreasing establishes a feasible count; splitting can increase
    it to the DP-wide count. Repartition with VERL's Karmarkar-Karp algorithm without
    exceeding the token limit, keeping the feasible plan if repacking fails
    or worsens the descending workload profile. Execute expensive batches first
    to align work across DP groups. This is a heuristic, not a runtime guarantee.

    Tensor materialization and DP synchronization remain outside this pure
    packing policy.
    """
    _validate_partition_inputs(token_counts, max_tokens, target_partition_count)

    longest_sequence = max(token_counts, default=0)
    if max_tokens < longest_sequence:
        raise ValueError(f"max_tokens={max_tokens} must be >= longest sequence ({longest_sequence})")

    order = sorted(range(len(token_counts)), key=lambda index: token_counts[index], reverse=True)
    partitions: list[list[int]] = []
    partition_tokens: list[int] = []
    for sample_index in order:
        sample_tokens = int(token_counts[sample_index])
        for partition_index, used_tokens in enumerate(partition_tokens):
            if used_tokens + sample_tokens <= max_tokens:
                partitions[partition_index].append(sample_index)
                partition_tokens[partition_index] = used_tokens + sample_tokens
                break
        else:
            partitions.append([sample_index])
            partition_tokens.append(sample_tokens)

    if target_partition_count is not None:
        if target_partition_count > len(token_counts):
            raise ValueError(
                f"target partition count {target_partition_count} exceeds sample count {len(token_counts)}"
            )
        if target_partition_count < len(partitions):
            raise ValueError(
                f"target partition count {target_partition_count} is below required count {len(partitions)}"
            )
        while len(partitions) < target_partition_count:
            splittable = [index for index, partition in enumerate(partitions) if len(partition) > 1]
            if not splittable:
                raise RuntimeError("cannot reach target partition count: no non-singleton partition remains")
            split_index = max(splittable, key=lambda index: partition_tokens[index])
            sample_index = partitions[split_index].pop()
            sample_tokens = int(token_counts[sample_index])
            partition_tokens[split_index] -= sample_tokens
            partitions.append([sample_index])
            partition_tokens.append(sample_tokens)

    return _balance_partitions(token_counts, max_tokens, partitions)


def _balance_partitions(
    token_counts: Sequence[int],
    max_tokens: int,
    fallback: list[list[int]],
) -> tuple[tuple[int, ...], ...]:
    # This compute proxy does not model communication or vision costs.
    costs = [calculate_workload(int(length)) for length in token_counts]

    def workload(partition: Sequence[int]) -> int:
        return sum(costs[index] for index in partition)

    def ordered(partitions: list[list[int]]) -> tuple[tuple[int, ...], ...]:
        return tuple(
            sorted((tuple(sorted(part)) for part in partitions), key=lambda part: (-workload(part), part))
        )

    baseline = ordered(fallback)
    if not fallback:
        return baseline
    partitions = karmarkar_karp(costs, len(fallback), equal_size=False)
    if any(not part or sum(token_counts[index] for index in part) > max_tokens for part in partitions):
        return baseline
    balanced = ordered(partitions)
    return balanced if tuple(map(workload, balanced)) <= tuple(map(workload, baseline)) else baseline


def _validate_partition_inputs(
    token_counts: Sequence[int],
    max_tokens: int,
    target_partition_count: int | None,
) -> None:
    if max_tokens < 0:
        raise ValueError(f"max_tokens must be non-negative, got {max_tokens}")
    if any(token_count < 0 for token_count in token_counts):
        raise ValueError("token_counts must be non-negative")
    if target_partition_count is not None and target_partition_count < 0:
        raise ValueError(f"target partition count must be non-negative, got {target_partition_count}")
