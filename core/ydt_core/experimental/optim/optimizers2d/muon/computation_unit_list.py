from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from .computation_unit import plan_matrices
from .planning import auto_chunks_per_moe, expert_slices

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from torch import Tensor

    from .computation_unit import ComputationUnit

_EXPERT_NDIM = 3


@dataclasses.dataclass(frozen=True)
class ParameterLayout:
    global_shape: tuple[int, ...]
    global_numel: int
    shard_sizes: tuple[int, ...]
    lr_shape: tuple[int, int]
    ns_step_flops: int


@dataclasses.dataclass(frozen=True)
class ComputationUnitList:
    """All computations in one parameter group, independent of execution stages."""

    units: tuple[ComputationUnit, ...]
    layouts: Mapping[Tensor, ParameterLayout]

    def __iter__(self) -> Iterator[ComputationUnit]:
        return iter(self.units)

    def __len__(self) -> int:
        return len(self.units)

    def split_experts(
        self,
        *,
        chunks_per_tensor: int,
        world_size: int,
        ns_steps: int,
    ) -> ComputationUnitList:
        target = sum(unit.cost for unit in self) / world_size
        units = []
        for unit in self:
            if len(unit.shape) != _EXPERT_NDIM or not unit.can_split_experts():
                units.append(unit)
                continue
            count = auto_chunks_per_moe(
                unit.cost,
                target_per_rank=target,
                user_min=chunks_per_tensor,
                num_experts=unit.shape[0],
            )
            chunk_costs: dict[tuple[int, ...], int] = {}
            for start, end, shape in expert_slices(
                (unit.shape[0], unit.shape[1], unit.shape[2]), count
            ):
                if shape not in chunk_costs:
                    _, step_flops = plan_matrices(
                        unit.model, unit.key, shape, unit.param.dtype
                    )
                    chunk_costs[shape] = step_flops * ns_steps
                units.append(
                    dataclasses.replace(
                        unit,
                        flat_start=start,
                        flat_end=end,
                        shape=shape,
                        cost=chunk_costs[shape],
                        expert_chunk=True,
                    )
                )
        return ComputationUnitList(tuple(units), self.layouts)
