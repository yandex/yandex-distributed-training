import logging
import math
import os
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import pynvml
import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import _random

from ydt_core.device import device_type
from ydt_core.distributed.init import set_determinism as scoped_determinism
from ydt_core.testing.parametrize import parametrize_product as parametrize_product

logger = logging.getLogger(__name__)

GPUS = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
if GPUS == [""]:
    GPUS = [str(i) for i in range(torch.cuda.device_count())]
XDIST_WORKERS = int(os.getenv("PYTEST_XDIST_WORKER_COUNT", "1"))


@contextmanager
def set_determinism(
    *, seed: int | None = None, deterministic: bool = False, distributed: bool = False
) -> Iterator[None]:
    """Scope backend flags and seed a test. RNG streams advance normally.

    Use distributed=True inside a distributed worker to initialize DTensor's
    RNG tracker without synchronizing generator states on the first random op.
    """
    if distributed:
        if seed is None:
            raise ValueError("DTensor seeding requires an explicit seed")
        group = dist.group.WORLD
        if group is None:
            raise RuntimeError("DTensor seeding requires an initialized process group")
        _random.manual_seed(seed, DeviceMesh.from_group(group, device_type))
    with scoped_determinism(seed=seed, deterministic=deterministic):
        yield


def similarity(x: torch.Tensor, y: torch.Tensor) -> float:
    """Computes the difference between two tensors. Small values (e.g., <0.001) typically indicate high similarity.

    Equivalent to ||x - y||^2 / (||x||^2 + ||y||^2).

    Reference: https://github.com/deepseek-ai/DeepGEMM/blob/main/deep_gemm/testing/numeric.py#L5.
    """
    x, y = x.double(), y.double()
    denominator = (x * x + y * y).sum()
    if torch.allclose(denominator, torch.zeros_like(denominator)):
        return 1.0
    return (2 * (x * y).sum() / denominator).item()


def is_close(x: torch.Tensor, y: torch.Tensor, threshold: float = 1e-3) -> bool:
    return 1 - similarity(x, y) < threshold


def assert_close(
    x: torch.Tensor | None, y: torch.Tensor | None, threshold: float = 1e-3
) -> None:
    assert x is not None and y is not None
    sim = similarity(x, y)
    assert 1 - sim < threshold, f"{1 - sim:.5f} >= {threshold:.5f}"


def get_pytest_worker_id() -> int | None:
    maybe_worker_id = os.environ.get("PYTEST_XDIST_WORKER")
    if maybe_worker_id:
        return int(re.findall(r"\d+", maybe_worker_id)[0])
    return None


def get_assigned_gpus(number_of_required_gpus: int = 1) -> list[str]:
    assigned_gpus = []
    maybe_worker_id = get_pytest_worker_id()
    coef = len(GPUS) / XDIST_WORKERS
    if maybe_worker_id is not None:
        assigned_gpus.extend(
            [
                GPUS[int(maybe_worker_id * coef + idx) % len(GPUS)]
                for idx in range(number_of_required_gpus)
            ]
        )
    return assigned_gpus


def get_current_pid_gpus() -> list[str]:
    # Check actually available gpus for current process
    pynvml.nvmlInit()
    try:
        used: list[int] = []
        all_uuids: list[str] = []
        for phys_idx in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(phys_idx)
            gpu_uuid = pynvml.nvmlDeviceGetUUID(handle).removeprefix("GPU-")
            all_uuids.append(gpu_uuid)

        for logic_idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(logic_idx)
            uuid = str(props.uuid)
            used.append(all_uuids.index(uuid))
        return [str(idx) for idx in sorted(used)]
    finally:
        pynvml.nvmlShutdown()


def check_gpu_assignment() -> None:
    assigned = os.getenv("PYTEST_ASSIGNED_CUDA_DEVICES")
    if assigned is None:
        return
    assigned_gpus = assigned.split(",") if assigned else []
    available_gpus = get_current_pid_gpus()
    assert available_gpus == assigned_gpus, (
        "Assigned devices does not match actual. Gpu assignment failed! Can't proceed."
        f" {available_gpus=} != {assigned_gpus=}"
    )


def requires_gpu[**P, R](
    arch: tuple[int, int] | None = None, n: int = 1
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator to skip tests if GPU requirements are not met.

    Args:
        arch (tuple[int, int], optional): Minimum GPU architecture (e.g., (7, 0), (8, 0), (9, 0))
        n (int, optional): Number of GPUs required (default: 1)
    """

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        # Check if CUDA is available
        if not torch.cuda.is_available():
            return pytest.mark.skip(reason="CUDA is not available.")(func)

        # Check number of GPUs
        if torch.cuda.device_count() < n:
            return pytest.mark.skip(
                reason=f"Insufficient GPUs: {n} required, {torch.cuda.device_count()} available."
            )(func)

        # Check architecture if specified
        if arch is not None:
            # Check if all available GPUs meet the architecture requirement
            for i in range(torch.cuda.device_count()):
                device_arch = torch.cuda.get_device_capability(i)
                if device_arch < arch:
                    return pytest.mark.skip(
                        reason=f"GPU architecture {device_arch} is less than required {arch}."
                    )(func)

        # Check that n is a power of 2
        assert math.log2(n).is_integer(), (
            "Please set n in @requires_gpu decorator as a power of 2"
        )

        return pytest.mark.gpu(n=n)(func)

    return decorator
