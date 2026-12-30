"""Shared helpers for 2D matrix optimizers (e.g. Muon): markers, hooks, param shape rules."""

import heapq

import torch.nn as nn

__all__ = [
    "MIN_2D_OPTIMIZER_PARAM_NDIM",
    "assert_parent_chain_has_2d_transform_hooks",
    "get_experts_presplit",
    "has_2d_optimizer_transform_hooks",
    "split_hierarchical_matrices",
]

# Muon and similar optimizers apply to plain 2D parameter tensors.
MIN_2D_OPTIMIZER_PARAM_NDIM = 2


def has_2d_optimizer_transform_hooks(module: nn.Module) -> bool:
    return callable(getattr(module, "transform_2d", None)) and callable(
        getattr(module, "reverse_transform_2d", None)
    )


def assert_parent_chain_has_2d_transform_hooks(
    *,
    module_name: str,
    modules_by_name: dict[str, nn.Module],
) -> None:
    if not module_name:
        return

    parent_name = module_name.rsplit(".", 1)[0] if "." in module_name else ""
    while True:
        parent_module = modules_by_name.get(parent_name)
        if parent_module is None:
            break
        assert has_2d_optimizer_transform_hooks(parent_module), (
            f"Module `{module_name}` uses use_2d_optimizer=True but parent "
            f"`{parent_name or '<root>'}` does not define both "
            "`transform_2d` and `reverse_transform_2d`. "
            "Composed 2D transforms would not apply correctly along this path."
        )
        if not parent_name:
            break
        if "." not in parent_name:
            parent_name = ""
        else:
            parent_name = parent_name.rsplit(".", 1)[0]


def split_hierarchical_matrices(
    experts_pre_split: list[list[int]], n_extra_splits: int
) -> tuple[list[list[int]], int]:
    """Iteratively halve the largest available chunk ``n_extra_splits`` times.

    Each split increases the total number of chunks by one. Returns the post-split
    configuration and the smallest chunk size that resulted.
    """
    splits = [sublist[:] for sublist in experts_pre_split]

    pq: list[tuple[int, int]] = []
    for matrix_idx, chunks in enumerate(splits):
        for size in chunks:
            heapq.heappush(pq, (-size, matrix_idx))

    for _ in range(n_extra_splits):
        if not pq:
            break

        neg_size, matrix_idx = heapq.heappop(pq)
        current_size = -neg_size

        if current_size % 2 != 0:
            raise ValueError(f"Cannot split odd size {current_size} by half.")

        new_size = current_size // 2

        target_list = splits[matrix_idx]
        idx_to_update = target_list.index(current_size)
        target_list[idx_to_update : idx_to_update + 1] = [new_size, new_size]

        heapq.heappush(pq, (-new_size, matrix_idx))
        heapq.heappush(pq, (-new_size, matrix_idx))

    all_chunks = [s for sublist in splits for s in sublist]
    actual_min = min(all_chunks) if all_chunks else 0

    return splits, actual_min


def get_experts_presplit(
    num_experts: int, num_expert_weights: int, ep: int
) -> tuple[list[list[int]], int]:
    """Pre-split expert matrices so each EP shard is treated as a separate weight."""
    assert num_experts % ep == 0, "Can't split experts uniformly"
    assert ep >= 1, "Unexpected"
    presplit: list[list[int]] = []
    total_expert_parameters = 0
    ep_shard_size = num_experts // ep
    for _ in range(num_expert_weights):
        presplit.append([ep_shard_size] * ep)
        total_expert_parameters += ep
    return presplit, total_expert_parameters
