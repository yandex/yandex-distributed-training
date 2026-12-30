import math

import attrs
import torch
import torch.nn as nn

BASE_INIT_STD = 0.02


@attrs.define(frozen=True)
class WeightInitConfig:
    input_std: float = BASE_INIT_STD
    output_std: float = BASE_INIT_STD


def output_init_std(num_layers: int, *, base_std: float = BASE_INIT_STD) -> float:
    if num_layers <= 0:
        raise ValueError("num_layers must be positive")
    return base_std / math.sqrt(2.0 * num_layers)


def initialize_tensor_normal(
    tensor: torch.Tensor, *, std: float = BASE_INIT_STD
) -> None:
    nn.init.normal_(tensor, mean=0.0, std=std)


def initialize_linear_normal(linear: nn.Linear, *, std: float = BASE_INIT_STD) -> None:
    initialize_tensor_normal(linear.weight, std=std)
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)


__all__ = [
    "BASE_INIT_STD",
    "WeightInitConfig",
    "initialize_linear_normal",
    "initialize_tensor_normal",
    "output_init_std",
]
