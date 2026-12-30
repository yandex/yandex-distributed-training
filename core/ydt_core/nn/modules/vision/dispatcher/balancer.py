"""Cost-aware placement of vision work across compute ranks."""

import heapq
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class VisionTask:
    """An independently assignable image and its balancing-relevant metadata."""

    source: int
    cost: int


def _peek_current_load(
    heap: list[tuple[int, int]], loads: Sequence[int]
) -> tuple[int, int]:
    while heap[0][0] != loads[heap[0][1]]:
        heapq.heappop(heap)
    return heap[0]


class GreedyVisionBalancer:
    """Deterministic locality-aware longest-processing-time-first assignment."""

    def __call__(
        self,
        tasks: Sequence[VisionTask],
        rank_to_node: Sequence[int],
    ) -> list[int]:
        num_ranks = len(rank_to_node)
        if num_ranks < 1:
            raise ValueError(f"num_ranks must be positive, got {num_ranks}")
        if any(task.cost < 0 for task in tasks):
            raise ValueError(f"vision costs must be non-negative, got {tasks}")
        if any(not 0 <= task.source < num_ranks for task in tasks):
            raise ValueError(f"vision task source is outside [0, {num_ranks}): {tasks}")

        assignments = [0] * len(tasks)
        loads = [0] * num_ranks

        global_heap = [(0, rank) for rank in range(num_ranks)]
        heapq.heapify(global_heap)
        node_heaps: dict[int, list[tuple[int, int]]] = {}
        for rank, node in enumerate(rank_to_node):
            node_heaps.setdefault(node, []).append((0, rank))
        for heap in node_heaps.values():
            heapq.heapify(heap)

        for image_index in sorted(range(len(tasks)), key=lambda i: (-tasks[i].cost, i)):
            task = tasks[image_index]
            min_load, rank = _peek_current_load(global_heap, loads)
            if loads[task.source] == min_load:
                rank = task.source
            else:
                node_min_load, node_rank = _peek_current_load(
                    node_heaps[rank_to_node[task.source]], loads
                )
                if node_min_load == min_load:
                    rank = node_rank

            assignments[image_index] = rank
            if task.cost > 0:
                loads[rank] += task.cost
                heapq.heappush(global_heap, (loads[rank], rank))
                heapq.heappush(node_heaps[rank_to_node[rank]], (loads[rank], rank))
        return assignments
