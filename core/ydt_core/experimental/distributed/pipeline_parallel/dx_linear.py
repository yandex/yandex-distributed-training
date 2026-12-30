from abc import ABC
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn

from .common import GradWRecord, GradWSpec, StageControllerMode
from .meta_run.stage_controller import StageController

if TYPE_CHECKING:
    from collections.abc import Callable


def grad_w_no_bias(
    input: torch.Tensor, grad_output: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    with torch.no_grad():
        grad_w = grad_output.t().mm(input)
        return (grad_w,)


def grad_w_with_bias(
    input: torch.Tensor, grad_output: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    with torch.no_grad():
        grad_w = grad_output.t().mm(input)
        grad_b = grad_output.sum(0)
    return grad_w, grad_b


class DXLinearFunction(torch.autograd.Function):
    """Custom autograd function for a DXlinear layer."""

    @staticmethod
    def forward(
        ctx: Any,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        gradw_kwargs: list[GradWRecord] | None = None,
    ) -> torch.Tensor:
        ctx.save_for_backward(input, weight, bias)

        ctx.gradw_kwargs = gradw_kwargs
        return torch.nn.functional.linear(input, weight, bias)

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None]:
        """Backward pass: Computes gradients for input, weight, and bias.

        Args:
            ctx:          Context object with saved tensors.
            grad_output:  Gradient of the loss with respect to the output of this layer.
                          Shape: (N, out_features)
        """
        input, weight, bias = ctx.saved_tensors

        grad_input = grad_weight = grad_bias = None

        if ctx.needs_input_grad[0]:
            grad_input = grad_output.mm(weight)

        if ctx.needs_input_grad[1]:
            if ctx.gradw_kwargs is None:
                grad_weight = grad_output.t().mm(input)
                if bias is not None:
                    grad_bias = grad_output.sum(0)
            else:
                params: tuple[torch.Tensor, ...]
                grad_w_spec: GradWSpec
                if bias is not None:
                    grad_w_func = grad_w_with_bias
                    grad_w_spec = {"num_inputs": 2, "num_outputs": 2}
                    params = (weight, bias)
                else:
                    grad_w_func = grad_w_no_bias
                    grad_w_spec = {"num_inputs": 2, "num_outputs": 1}
                    params = (weight,)
                # Keep only one gradw_kwargs entry at a time
                ctx.gradw_kwargs.clear()
                ctx.gradw_kwargs.append(
                    {
                        "grad_w_func": grad_w_func,
                        "inputs": (input, grad_output),
                        "params": params,
                        "grad_w_spec": grad_w_spec,
                    }
                )

        return grad_input, grad_weight, grad_bias, None


class ModuleDX(torch.nn.Module, ABC):
    """Abstract class for modules that support GradW."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self._gradw_kwargs: list[GradWRecord] = []

    @property
    def gradw_kwargs(self) -> list[GradWRecord] | None:
        stage_controller = StageController()
        if stage_controller.get_mode() == StageControllerMode.IDLE:
            return None
        else:
            return self._gradw_kwargs

    @gradw_kwargs.setter
    def gradw_kwargs(self, value: list[GradWRecord]) -> None:
        self._gradw_kwargs = value


class Linear(nn.Linear, ModuleDX):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(in_features, out_features, bias, device, dtype)

    def post_init(self) -> None:
        self._gradw_kwargs = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        apply = cast(
            "Callable[[torch.Tensor, torch.Tensor, torch.Tensor | None, list[GradWRecord] | None], torch.Tensor]",
            DXLinearFunction.apply,
        )
        return apply(x, self.weight, self.bias, self.gradw_kwargs)
