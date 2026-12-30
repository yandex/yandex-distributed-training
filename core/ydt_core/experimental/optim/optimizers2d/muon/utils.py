"""Newton-Schulz and LR helpers shared by 2D matrix optimizers."""

import math
from collections.abc import Sequence
from typing import cast

import torch
from torch import Tensor

__all__ = [
    "_fused_chunk_apply",
    "_fused_chunk_apply_eager",
    "_fused_momentum_step",
    "_fused_momentum_step_eager",
    "_fused_muon_update",
    "adjust_lr_for_2d_matrix_optimizer",
    "adjust_lr_for_muon",
    "zeropower_via_newtonschulz5",
    "zeropower_via_newtonschulz5_batched",
    "zeropower_via_newtonschulz5_batched_eager",
    "zeropower_via_newtonschulz5_eager",
]

_MATRIX_NDIM = 2
_BATCHED_MATRIX_NDIM = 3


def zeropower_via_newtonschulz5_eager(
    g: Tensor, steps: int = 5, eps: float = 1e-7
) -> Tensor:
    assert g.ndim == _MATRIX_NDIM, f"Expected 2D tensor, got {g.ndim}D"
    a, b, c = 3.4445, -4.7750, 2.0315

    x = g.bfloat16()
    x = x / (x.norm() + eps)

    transposed = g.size(0) > g.size(1)
    if transposed:
        x = x.T

    for _ in range(steps):
        a_matrix = x @ x.T
        b_matrix = b * a_matrix + c * (a_matrix @ a_matrix)
        x = a * x + b_matrix @ x

    if transposed:
        x = x.T

    return cast("Tensor", x)


@torch.compile
def zeropower_via_newtonschulz5(g: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
    return zeropower_via_newtonschulz5_eager(g, steps=steps, eps=eps)


def zeropower_via_newtonschulz5_batched_eager(
    g: Tensor, steps: int = 5, eps: float = 1e-7
) -> Tensor:
    assert g.ndim == _BATCHED_MATRIX_NDIM, f"Expected 3D tensor, got {g.ndim}D"
    a, b, c = 3.4445, -4.7750, 2.0315

    x = g.bfloat16()
    x = x / (x.norm(dim=(1, 2), keepdim=True) + eps)

    transposed = g.size(1) > g.size(2)
    if transposed:
        x = x.transpose(1, 2)

    for _ in range(steps):
        a_matrix = x @ x.transpose(1, 2)
        b_matrix = b * a_matrix + c * (a_matrix @ a_matrix)
        x = a * x + b_matrix @ x

    if transposed:
        x = x.transpose(1, 2).contiguous()

    return cast("Tensor", x)


@torch.compile
def zeropower_via_newtonschulz5_batched(
    g: Tensor, steps: int = 5, eps: float = 1e-7
) -> Tensor:
    return zeropower_via_newtonschulz5_batched_eager(g, steps=steps, eps=eps)


def adjust_lr_for_2d_matrix_optimizer(lr: float, param_shape: Sequence[int]) -> float:
    assert len(param_shape) >= _MATRIX_NDIM, "Parameter must be at least 2D"
    dim0, dim1 = param_shape[0], param_shape[1]
    adjusted_ratio = 0.2 * math.sqrt(max(dim0, dim1))
    return lr * adjusted_ratio


def adjust_lr_for_muon(lr: float, param_shape: Sequence[int]) -> float:
    """Deprecated alias for :func:`adjust_lr_for_2d_matrix_optimizer`."""
    return adjust_lr_for_2d_matrix_optimizer(lr, param_shape)


@torch.compile
def _fused_muon_update(
    params: list[Tensor],
    updates: list[Tensor],
    decay_factor: Tensor,
    update_scales: Tensor,
) -> None:
    for i in range(len(params)):
        params[i].mul_(decay_factor).add_(updates[i], alpha=update_scales[i].item())


def _fused_momentum_step_eager(
    bufs: list[Tensor],
    grads: list[Tensor],
    momentum: float,
    nesterov: bool,
) -> list[Tensor]:
    """Apply ``buf ← momentum*buf + grad`` and return the prep'd grads.

    Returns ``grad + momentum*buf`` per param if ``nesterov`` else ``buf``
    itself (a reference, not a copy).
    """
    prepared: list[Tensor] = []
    for i in range(len(bufs)):
        bufs[i].mul_(momentum).add_(grads[i])
        prepared.append(grads[i].add(bufs[i], alpha=momentum) if nesterov else bufs[i])
    return prepared


@torch.compile
def _fused_momentum_step(
    bufs: list[Tensor],
    grads: list[Tensor],
    momentum: float,
    nesterov: bool,
) -> list[Tensor]:
    return _fused_momentum_step_eager(bufs, grads, momentum, nesterov)


def _fused_chunk_apply_eager(
    slices: list[Tensor],
    updates: list[Tensor],
    neg_alphas: list[float],
) -> None:
    # Scale in add_ rather than mutating BF16 updates before accumulation.
    groups: dict[float, tuple[list[Tensor], list[Tensor]]] = {}
    for target, update, alpha in zip(slices, updates, neg_alphas, strict=True):
        targets, sources = groups.setdefault(alpha, ([], []))
        targets.append(target)
        sources.append(update)
    for alpha, (targets, sources) in groups.items():
        torch._foreach_add_(targets, sources, alpha=alpha)


def _fused_chunk_apply(
    slices: list[Tensor],
    updates: list[Tensor],
    neg_alphas: list[float],
) -> None:
    # Group lengths vary with the exchange plan; avoid Dynamo recompilation.
    _fused_chunk_apply_eager(slices, updates, neg_alphas)
