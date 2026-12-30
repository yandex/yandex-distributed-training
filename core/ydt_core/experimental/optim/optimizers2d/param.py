"""Parameter wrapper returned by 2D optimizer model transform hooks."""

from torch import Tensor

__all__ = ["Optimizer2DParam"]

_MIN_2D_PARAM_NDIM = 2
_BATCHED_2D_PARAM_NDIM = 3


class Optimizer2DParam:
    """Wrapped parameter tensor produced by model 2D optimizer transform hooks.

    Carries the tensor, a flag indicating whether the batched orthogonalization
    variant should be used, and the shape used for LR scaling.
    """

    def __init__(
        self,
        tensor: Tensor,
        can_use_batched_operation: bool = False,
        shape: tuple[int, int] | None = None,
    ):
        self.tensor = tensor
        if can_use_batched_operation and tensor.ndim != _BATCHED_2D_PARAM_NDIM:
            raise ValueError(
                "Optimizer2DParam with can_use_batched_operation=True expects 3D tensor, "
                f"got shape {tuple(tensor.shape)}."
            )
        self.can_use_batched_operation = can_use_batched_operation
        if shape is not None:
            self.shape = shape
            return
        if tensor.ndim < _MIN_2D_PARAM_NDIM:
            raise ValueError(
                f"Optimizer2DParam expects tensor with ndim >= 2 for lr scaling, "
                f"got {tensor.ndim}."
            )
        if can_use_batched_operation and tensor.ndim == _BATCHED_2D_PARAM_NDIM:
            self.shape = (int(tensor.shape[1]), int(tensor.shape[2]))
        else:
            self.shape = (int(tensor.shape[0]), int(tensor.shape[1]))
