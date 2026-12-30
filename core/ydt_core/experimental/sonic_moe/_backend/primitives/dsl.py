# Copyright (c) 2025, Tri Dao.
# Extracted utility functions without the FFI modifications. See ../licenses/NOTICE.md.
# ruff: noqa
# mypy: disable-error-code="assignment"
# fmt: off

from typing import Tuple
from functools import lru_cache
import os
import re
import torch
import cutlass
from cutlass import Int32, Int64, Float16, BFloat16, Float32
from .arguments import mlir_namedtuple as mlir_namedtuple, ParamsBase as ParamsBase

torch2cute_dtype_map = {
    torch.float16: Float16,
    torch.bfloat16: BFloat16,
    torch.float32: Float32,
    torch.int32: Int32,
    torch.int64: Int64,
    torch.float8_e4m3fn: cutlass.Float8E4M3FN,
    torch.float8_e5m2: cutlass.Float8E5M2,
    torch.float8_e8m0fnu: cutlass.Float8E8M0FNU,
    # Packed fp4: dlpack presents the logical (doubled) K extent to the DSL.
    torch.float4_e2m1fn_x2: cutlass.Float4E2M1FN,
}


@lru_cache
def get_device_multiprocessor_count(device_id: int = 0) -> int:
    return cutlass.utils.HardwareInfo(device_id).get_device_multiprocessor_count()


@lru_cache
def get_max_active_clusters(
    cluster_size: int,
    device_capacity: Tuple[int, int] | None = None,
    device_id: int = 0,
) -> int:
    if device_capacity is None:
        device_capacity = get_device_capacity()
    if device_capacity[0] < 9:
        if cluster_size != 1:
            raise ValueError("SM8x kernels do not support CTA clusters; cluster_size must be 1")
        return get_device_multiprocessor_count(device_id)
    return cutlass.utils.HardwareInfo(device_id).get_max_active_clusters(cluster_size=cluster_size)


def _parse_arch_str(arch_str: str) -> Tuple[int, int]:
    """Parse arch string (e.g. 'sm_90', 'sm90', '90', 'sm_100a') to (major, minor) tuple."""
    match = re.match(r"^(?:sm_?)?(\d+)(\d)([af]?)$", arch_str.strip(), re.IGNORECASE)
    if not match:
        raise ValueError(f"Invalid YDT_SONIC_ARCH format: {arch_str!r} (expected e.g. '90', 'sm_90')")
    major, minor, _ = match.groups()
    return int(major), int(minor)


@lru_cache
def _get_device_capacity_cached(device: torch.device = None) -> Tuple[int, int]:
    """Return (major, minor) device capability.

    Override with YDT_SONIC_ARCH (e.g. 'sm_90' or '90') for CPU-only compilation
    without a GPU present.
    """
    arch_override = os.environ.get("YDT_SONIC_ARCH")
    if arch_override is not None:
        return _parse_arch_str(arch_override)
    return torch.cuda.get_device_capability(device)


def get_device_capacity(
    device: torch.device | torch.Tensor | None = None,
) -> Tuple[int, int]:
    """Return (major, minor) device capability.

    Override with YDT_SONIC_ARCH (e.g. 'sm_90' or '90') for CPU-only compilation
    without a GPU present.

    Accepts either a ``torch.device`` or a tensor and canonicalizes to the
    underlying device before consulting the cached helper. This avoids leaking
    tensors through the LRU cache key.
    """
    if isinstance(device, torch.Tensor):
        device = device.device
    return _get_device_capacity_cached(device)


__all__ = [
    'ParamsBase',
    'get_device_capacity',
    'get_device_multiprocessor_count',
    'get_max_active_clusters',
    'mlir_namedtuple',
    'torch2cute_dtype_map',
]
