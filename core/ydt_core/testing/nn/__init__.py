from collections.abc import Callable

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor
from ya_fsdp import RaggedShardDTensor

from ydt_core.distributed.clip_grad import clip_grad_norm_

AssertCloseFnT = Callable[[torch.Tensor, torch.Tensor], None]


def full_tensor(tensor: torch.Tensor | DTensor | RaggedShardDTensor) -> torch.Tensor:
    if isinstance(tensor, (DTensor, RaggedShardDTensor)):
        return tensor.full_tensor()
    elif isinstance(tensor, torch.Tensor):
        return tensor
    else:
        raise ValueError(f"{type(tensor)}")


def assert_close_parameters(
    model1: nn.Module,
    model2: nn.Module,
    assert_close_fn: AssertCloseFnT = torch.testing.assert_close,
) -> None:
    for p1, p2 in zip(model1.parameters(), model2.parameters(), strict=True):
        assert_close_fn(full_tensor(p1), full_tensor(p2))


def assert_close_gradients(
    model1: nn.Module,
    model2: nn.Module,
    assert_close_fn: AssertCloseFnT = torch.testing.assert_close,
) -> None:
    for p1, p2 in zip(model1.parameters(), model2.parameters(), strict=True):
        assert p1.grad is not None and p2.grad is not None
        assert_close_fn(full_tensor(p1.grad), full_tensor(p2.grad))


def assert_close_gradients_with_clip(
    model1: nn.Module,
    model2: nn.Module,
    assert_close_fn: AssertCloseFnT = torch.testing.assert_close,
) -> None:
    assert_close_gradients(model1, model2, assert_close_fn=assert_close_fn)

    grad_norm_1 = clip_grad_norm_(
        model1.parameters(),
        max_norm=1.0,
    )
    grad_norm_2 = clip_grad_norm_(
        model2.parameters(),
        max_norm=1.0,
    )
    assert_close_fn(full_tensor(grad_norm_1), full_tensor(grad_norm_2))

    assert_close_gradients(model1, model2, assert_close_fn=assert_close_fn)
