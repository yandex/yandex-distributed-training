import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._dtensor_spec import DTensorSpec
from torch.distributed.tensor._ops._math_ops import _NormPartial
from torch.distributed.tensor.placement_types import (
    Partial,
    Placement,
    Replicate,
    Shard,
)
from ya_fsdp import RaggedShard, RaggedShardDTensor


@dataclass(frozen=True, slots=True)
class _NormGroup:
    mesh: DeviceMesh | None
    placements: tuple[Placement, ...]
    device: torch.device
    dtype: torch.dtype


def _get_norm_placements(
    spec: DTensorSpec, norm_partial: Placement
) -> tuple[Placement, ...] | None:
    norm_placements: list[Placement] = []
    for placement in spec.placements:
        if isinstance(placement, RaggedShard | Shard):
            norm_placements.append(norm_partial)
        elif isinstance(placement, Replicate):
            norm_placements.append(placement)
        else:
            return None
    return tuple(norm_placements)


def _get_local_tensor_and_norm_group(
    grad: torch.Tensor, norm_partial: Placement
) -> tuple[torch.Tensor, _NormGroup]:
    if isinstance(grad, DTensor | RaggedShardDTensor):
        local_tensor, spec = grad._local_tensor, grad._spec
    elif type(grad) is torch.Tensor:
        local_tensor, spec = grad, None
    else:
        raise TypeError(
            "clip_grad_norm_ only supports torch.Tensor, DTensor, and "
            f"RaggedShardDTensor gradients, got {type(grad).__name__}"
        )

    if spec is None:
        mesh = None
        norm_placements: tuple[Placement, ...] = ()
    else:
        maybe_norm_placements = _get_norm_placements(spec, norm_partial)
        if maybe_norm_placements is None:
            raise ValueError(
                f"clip_grad_norm_ does not support placements {spec.placements}"
            )
        norm_placements = maybe_norm_placements
        mesh = spec.mesh

    return local_tensor, _NormGroup(
        mesh,
        norm_placements,
        local_tensor.device,
        local_tensor.dtype,
    )


def _group_gradients(
    parameters: list[torch.Tensor], norm_type: float
) -> dict[_NormGroup, list[torch.Tensor]]:
    norm_partial = Partial("max") if norm_type == math.inf else _NormPartial(norm_type)
    groups: defaultdict[_NormGroup, list[torch.Tensor]] = defaultdict(list)
    for parameter in parameters:
        grad = parameter.grad
        if grad is None:
            continue
        local_tensor, group = _get_local_tensor_and_norm_group(grad, norm_partial)
        local_tensors = groups[group]
        if local_tensor.numel() > 0:
            local_tensors.append(local_tensor)
    return groups


def _norm_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype in (torch.float16, torch.complex64):
        return torch.float32
    if dtype == torch.complex128:
        return torch.float64
    return dtype


def _get_group_total_norm(
    group: _NormGroup, local_tensors: list[torch.Tensor], norm_type: float
) -> torch.Tensor:
    local_total_norm: torch.Tensor
    if local_tensors:
        local_total_norm = torch.linalg.vector_norm(
            torch.stack(torch._foreach_norm(local_tensors, norm_type)), norm_type
        )
    else:
        local_total_norm = torch.zeros(
            (), device=group.device, dtype=_norm_dtype(group.dtype)
        )

    if group.mesh is None:
        return local_total_norm
    local_total_norm = local_total_norm.to(_norm_dtype(group.dtype))
    total_norm: torch.Tensor = DTensor.from_local(
        local_total_norm,
        group.mesh,
        group.placements,
        run_check=False,
    ).full_tensor()
    return total_norm


def _get_total_norm(
    groups: dict[_NormGroup, list[torch.Tensor]],
    norm_type: float,
    fallback_device: torch.device,
    pp_mesh: DeviceMesh | None = None,
) -> torch.Tensor:
    if not groups:
        return torch.zeros((), device=fallback_device)

    group_norms = []
    pp_ranks = set(pp_mesh.mesh.reshape(-1).tolist()) if pp_mesh is not None else set()
    for group, local_tensors in groups.items():
        group_norm = _get_group_total_norm(group, local_tensors, norm_type)
        if pp_ranks and group.mesh is not None and norm_type != math.inf:
            # A world-sharded parameter's full norm already includes PP shards.
            # Divide its contribution before the final PP sum to count it once.
            copies = len(pp_ranks.intersection(group.mesh.mesh.reshape(-1).tolist()))
            group_norm = group_norm / copies ** (1.0 / norm_type)
        group_norms.append(group_norm)
    first_device = group_norms[0].device
    if len(group_norms) == 1:
        return group_norms[0]
    total_norm: torch.Tensor = torch.linalg.vector_norm(
        torch.stack([norm.to(first_device) for norm in group_norms]), norm_type
    )
    return total_norm


def reduce_over_pp_group(
    total_norm: torch.Tensor,
    norm_type: float,
    pp_mesh: DeviceMesh | None,
) -> torch.Tensor:
    """Merge per-PP-rank local grad norms into a global FP32 norm over the PP group.

    Each PP rank only sees the gradients of its own stage, so the local
    ``total_norm`` from ``torch.nn.utils.get_total_norm`` covers a disjoint
    subset of parameters. For a finite p-norm we combine via
    ``||g||_p = (sum_r ||g_r||_p^p) ** (1/p)``; for the inf-norm we take the
    elementwise max. Returns ``total_norm`` unchanged when ``pp_mesh`` is None.
    """
    if pp_mesh is None:
        return total_norm
    pp_group = pp_mesh.get_group()
    total_norm = total_norm.float()
    if math.isinf(norm_type):
        dist.all_reduce(total_norm, op=dist.ReduceOp.MAX, group=pp_group)
    else:
        total_norm **= norm_type
        dist.all_reduce(total_norm, op=dist.ReduceOp.SUM, group=pp_group)
        total_norm **= 1.0 / norm_type
    return total_norm


@torch.no_grad()
def clip_grad_norm_(
    parameters: torch.Tensor | Iterable[torch.Tensor],
    max_norm: float,
    norm_type: float = 2.0,
    error_if_nonfinite: bool = False,
    pp_mesh: DeviceMesh | None = None,
) -> torch.Tensor:
    """Clip gradients, reducing the PP norm in FP32 when pp_mesh is supplied."""
    norm_type = float(norm_type)
    if math.isnan(norm_type) or norm_type <= 0:
        raise ValueError(f"norm_type must be positive, got {norm_type}")

    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    else:
        parameters = list(parameters)

    groups = _group_gradients(parameters, norm_type)
    fallback_device = parameters[0].device if parameters else torch.device("cpu")
    total_norm = _get_total_norm(groups, norm_type, fallback_device, pp_mesh)
    total_norm = reduce_over_pp_group(total_norm, norm_type, pp_mesh)

    if error_if_nonfinite and not torch.isfinite(total_norm):
        raise RuntimeError(
            f"The total norm of order {norm_type} for gradients from parameters is "
            "non-finite, so it cannot be clipped. To disable this error and scale "
            "the gradients by the non-finite norm anyway, set "
            "error_if_nonfinite=False"
        )

    clip_groups: defaultdict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = (
        defaultdict(list)
    )
    for group, local_tensors in groups.items():
        if local_tensors:
            clip_groups[group.device, group.dtype].extend(local_tensors)

    clip_coef = torch.clamp(float(max_norm) / (total_norm + 1e-6), max=1.0)
    for (device, _), local_tensors in clip_groups.items():
        torch._foreach_mul_(local_tensors, clip_coef.to(device))
    return total_norm
