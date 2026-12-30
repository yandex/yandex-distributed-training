from collections.abc import Callable

import torch
import torch.nn as nn

from ydt_core.adapters import get_named_parameters
from ydt_core.testing.nn import full_tensor

TNamedCheckFn = Callable[[str, torch.Tensor, torch.Tensor], None]


def assert_close_gradients_by_name(
    reference_model: nn.Module,
    actual_model: nn.Module,
    assert_close_fn: TNamedCheckFn,
    *,
    actual_is_subset: bool = False,
) -> None:
    reference_parameters = dict(get_named_parameters(reference_model))
    actual_parameters = dict(get_named_parameters(actual_model))
    if actual_is_subset:
        unexpected_parameters = actual_parameters.keys() - reference_parameters.keys()
        assert not unexpected_parameters, (
            f"Unexpected actual model parameters: {sorted(unexpected_parameters)}"
        )
    else:
        missing_parameters = reference_parameters.keys() - actual_parameters.keys()
        unexpected_parameters = actual_parameters.keys() - reference_parameters.keys()
        assert not missing_parameters and not unexpected_parameters, (
            f"Model parameter names differ: missing={sorted(missing_parameters)}, "
            f"unexpected={sorted(unexpected_parameters)}"
        )

    for name, actual_parameter in actual_parameters.items():
        reference_parameter = reference_parameters[name]
        assert reference_parameter.grad is not None, f"{name} reference grad is None"
        assert actual_parameter.grad is not None, f"{name} actual grad is None"
        assert_close_fn(
            name,
            full_tensor(reference_parameter.grad),
            full_tensor(actual_parameter.grad),
        )
