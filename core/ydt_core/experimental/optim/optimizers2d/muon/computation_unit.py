from __future__ import annotations

import dataclasses
import os
import sys
from typing import TYPE_CHECKING

import torch

from ydt_core.experimental.optim.optimizers2d.pipeline_base import (
    DistributedAllToAllStepParams,
)

from .planning import ns_step_flops
from .utils import (
    zeropower_via_newtonschulz5,
    zeropower_via_newtonschulz5_batched,
    zeropower_via_newtonschulz5_batched_eager,
    zeropower_via_newtonschulz5_eager,
)

if TYPE_CHECKING:
    from torch import Tensor

    from ydt_core.experimental.optim.optimizers2d.optimizer2d_module import (
        Optimizer2dModule,
    )
    from ydt_core.experimental.optim.optimizers2d.param import Optimizer2DParam

_EXPERT_NDIM = 3

_USE_EAGER_KERNELS = (
    "debugpy" in sys.modules or os.environ.get("YDT_MUON_DISABLE_TORCH_COMPILE") == "1"
)


@dataclasses.dataclass(frozen=True)
class MuonStepParams(DistributedAllToAllStepParams):
    momentum: float
    nesterov: bool
    ns_steps: int
    ns_eps: float


def _ns_2d(grad: Tensor, *, steps: int, eps: float) -> Tensor:
    kernel = (
        zeropower_via_newtonschulz5_eager
        if _USE_EAGER_KERNELS
        else zeropower_via_newtonschulz5
    )
    return kernel(grad, steps=steps, eps=eps)


def _ns_3d(grad: Tensor, *, steps: int, eps: float) -> Tensor:
    kernel = (
        zeropower_via_newtonschulz5_batched_eager
        if _USE_EAGER_KERNELS
        else zeropower_via_newtonschulz5_batched
    )
    return kernel(grad, steps=steps, eps=eps)


def plan_matrices(
    model: Optimizer2dModule,
    key: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> tuple[tuple[int, int], int]:
    full = torch.empty(shape, device="meta", dtype=dtype)
    matrices = model.transform_2d({key: full})
    if not matrices:
        raise ValueError(f"transform_2d returned no matrices for {key}")
    lr_shape = next(iter(matrices.values())).shape
    return lr_shape, sum(
        ns_step_flops(tuple(m.tensor.shape)) for m in matrices.values()
    )


@dataclasses.dataclass(frozen=True, eq=False)
class ComputationUnit:
    """One independently reconstructible update; it owns no optimizer state."""

    param: Tensor
    param_name: str
    key: str
    shape: tuple[int, ...]
    lr_shape: tuple[int, int]
    flat_start: int
    flat_end: int
    cost: int
    model: Optimizer2dModule
    expert_chunk: bool = False

    @property
    def numel(self) -> int:
        return self.flat_end - self.flat_start

    def can_split_experts(self) -> bool:
        """Split only an expert batch preserved by every model transform."""
        if len(self.shape) != _EXPERT_NDIM:
            return False
        full = torch.empty(self.shape, device="meta", dtype=self.param.dtype)
        return all(
            matrix.can_use_batched_operation and matrix.tensor.shape[0] == self.shape[0]
            for matrix in self.transform(full).values()
        )

    def transform(self, full_input: Tensor) -> dict[str, Optimizer2DParam]:
        matrices = self.model.transform_2d({self.key: full_input})
        if not matrices:
            raise ValueError(f"transform_2d returned no matrices for {self.key}")
        for key in matrices:
            if "G_full" not in key:
                raise ValueError(f"Expected 'G_full' in transform key {key}")
        return matrices

    def compute(self, matrix: Optimizer2DParam, step: MuonStepParams) -> Tensor:
        kernel = _ns_3d if matrix.can_use_batched_operation else _ns_2d
        return kernel(matrix.tensor, steps=step.ns_steps, eps=step.ns_eps)

    def inverse(self, updates: dict[str, Tensor]) -> Tensor:
        result = self.model.reverse_transform_2d(updates)
        if len(result) != 1:
            raise ValueError(
                f"Expected one reconstructed update for {self.key}, got {tuple(result)}"
            )
        update = next(iter(result.values()))
        if update.numel() != self.numel:
            raise ValueError(
                f"Reconstructed update has {update.numel()} elements, expected {self.numel}"
            )
        return update.reshape(self.shape)

    def batch_key(
        self, matrix: Optimizer2DParam, step: MuonStepParams
    ) -> tuple[object, ...]:
        tensor = matrix.tensor
        return (
            type(self),
            type(self).compute,
            tensor.dtype,
            tensor.device,
            step.ns_steps,
            step.ns_eps,
        )
