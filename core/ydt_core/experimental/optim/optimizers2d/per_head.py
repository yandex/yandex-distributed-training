import torch
from torch import Tensor

from .optimizer2d_module import Optimizer2dModule
from .param import Optimizer2DParam

PER_HEAD_SUFFIX = ".per_head"


class PerHeadOptimizer2dModule(Optimizer2dModule):
    """Split tagged projections using their (axis, head count) layout."""

    per_head_projections: dict[str, tuple[int, int]]

    def head_layout_for(self, weight_name: str) -> tuple[int, int] | None:
        layout = self.per_head_projections.get(weight_name)
        if layout is None:
            return None
        axis, count = layout
        if axis not in (-2, -1, 0, 1) or count <= 0:
            raise ValueError(
                f"Invalid per-head matrix layout for {weight_name}: {layout}"
            )
        return axis % 2, count

    def _layout_for_transform_key(self, key: str) -> tuple[int, int] | None:
        if not key.endswith(PER_HEAD_SUFFIX):
            return None
        return self.head_layout_for(
            key.removesuffix(PER_HEAD_SUFFIX).removesuffix(".G_full")
        )

    def transform_2d(
        self, state_dict: dict[str, Tensor]
    ) -> dict[str, Optimizer2DParam]:
        matrices = {}
        for key, value in state_dict.items():
            layout = self._layout_for_transform_key(key)
            if layout is None:
                matrices[key] = Optimizer2DParam(value)
            else:
                axis, count = layout
                heads = torch.unflatten(value, axis, (count, -1)).movedim(axis, 0)
                matrices[key] = Optimizer2DParam(heads, can_use_batched_operation=True)
        return matrices

    def reverse_transform_2d(self, state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
        weights = {}
        for key, value in state_dict.items():
            layout = self._layout_for_transform_key(key)
            if layout is None:
                weights[key] = value
            else:
                axis, _ = layout
                original = key.removesuffix(PER_HEAD_SUFFIX)
                weights[original] = value.movedim(0, axis).flatten(axis, axis + 1)
        return weights
