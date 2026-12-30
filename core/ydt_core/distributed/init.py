# adopted from https://github.com/pytorch/torchtitan/blob/main/torchtitan/distributed/utils.py

import logging
import os
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import timedelta
from typing import TYPE_CHECKING, cast

import attrs
import torch
import torch.distributed as dist
import torch.distributed.tensor._random
from torch.distributed.device_mesh import DeviceMesh

from ydt_core.device import device_module, device_type

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from .parallel_dims import ParallelDims


@attrs.define(slots=False)
class CommConfig:
    init_timeout_seconds: int = 3600
    """Timeout for communication operations, during initialization and first train step."""

    train_timeout_seconds: int = 600
    """
    Timeout for communication operations after the first train step --
    usually a tighter bound than during initialization.
    """

    save_timeout_seconds: int = 3600

    sm_carveout: int | None = None

    deepgemm_sm_carveout: int | None = None
    """Number of SMs to leave free in DeepGEMM, independent of PyTorch's sm_carveout."""


def init_distributed(
    sm_carveout: int | None = None,
    enable_cpu_backend: bool = False,
    init_method: str | None = None,
    rank: int = -1,
    world_size: int = -1,
    *,
    deepgemm_sm_carveout: int | None = None,
) -> None:
    if (local_rank_str := os.getenv("LOCAL_RANK")) is not None:
        local_rank = int(local_rank_str)
    else:
        assert rank != -1
        local_rank = rank
    if torch.accelerator.is_available():
        device_module.set_device(torch.device(f"{device_type}:{local_rank}"))
        backend = dist.Backend.default_device_backend_map[device_type]
        if enable_cpu_backend:
            backend = f"{device_type}:{backend},cpu:gloo"
    else:
        assert enable_cpu_backend, (
            "No accelerator (CUDA/...) is available. "
            "Attach a GPU, or pass enable_cpu_backend=True for CPU-only init."
        )
        backend = "gloo"
    if deepgemm_sm_carveout is not None:
        from ydt_core.fp8.swiglu import sacrifice_deepgemm_sms  # noqa: PLC0415

        sacrifice_deepgemm_sms(deepgemm_sm_carveout)
    dist.init_process_group(
        backend=backend,
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        device_id=(
            device_module.current_device() if torch.accelerator.is_available() else None
        ),
    )
    if sm_carveout is not None:
        torch._C._set_sm_carveout_experimental(sm_carveout)


def set_pg_timeouts(timeout: timedelta, meshes: Iterable[DeviceMesh]) -> None:
    """Sets the timeout for all PGs in the provided mesh, and the default (world) group.

    Note: synchronizes via a barrier, before changing the timeouts. This is important, because
    otherwise you may face a race where the slow rank has not reached the timeout reduction point
    yet due to slow operations permitted under the old timeout value, but other faster ranks may
    start issuing collectives under the new shorter timeout and then immediately timeout.
    """
    logger.info(
        f"Synchronizing and adjusting timeout for all ProcessGroups to {timeout}."
    )
    # Ensure that all the ranks have reached the point of setting the new timeout-
    # otherwise, some ranks may issue collectives with the new/shorter timeout and
    # those may time out, before other ranks have finished with initialization done
    # under the old/slow timeout.
    dist.barrier()
    device_module.synchronize()
    for mesh in meshes:
        dist.distributed_c10d._set_pg_timeout(timeout, mesh.get_group())


def configure_determinism(
    device: torch.device | None = None,
    seed: int | None = None,
    deterministic: bool = False,
    parallel_dims: "ParallelDims | None" = None,
) -> None:
    """Configure the seed and determinism flags for the rest of the process.

    Set the same DTensor manual seed for all dimensions in world mesh.

    On a mesh, initialize DTensor's RNG tracker without its lazy broadcast
    of the device generator state. torch.manual_seed seeds the device RNG.
    """
    if deterministic:
        logger.info("Deterministic algorithm enabled (expect perf degradation).")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # env var for deterministic CuBLAS
        # https://pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    if parallel_dims is None:
        if seed is not None:
            torch.manual_seed(seed)
            os.environ["PYTHONHASHSEED"] = str(seed % 2**32)
            logger.debug(f"Single-process job using seed: {seed}.")
        return

    # to ensure we can control which ranks have same or different seeds, all ranks agree on a starting seed.
    # if user provides one, we use this. Otherwise rank 0 rolls the dice and everyone else uses that.
    if seed is None:
        # Extract the seed for torch's main generator on rank 0 and standardizes on using that to build
        # seeds for unique SPMD groups
        seed_tensor = torch.get_rng_state()[:8].to(
            device if device is not None else device_type
        )
        dist.broadcast(seed_tensor, src=0)
        seed = cast("int", seed_tensor.to("cpu").view(torch.uint64).item())

    logger.debug(f"Global Rank {dist.get_rank()} using seed: {seed}.")

    # The native RNGs and python RNG may not be important, but we seed them for consistency.
    torch.manual_seed(seed)
    # PYTHONHASHSEED can be a decimal number in the range [0, 2**32 - 1]
    os.environ["PYTHONHASHSEED"] = str(seed % 2**32)

    if parallel_dims is not None:
        torch.distributed.tensor._random.manual_seed(seed, parallel_dims.world_mesh)


@contextmanager
def set_determinism(
    device: torch.device | None = None,
    seed: int | None = None,
    deterministic: bool = False,
    parallel_dims: "ParallelDims | None" = None,
) -> Iterator[None]:
    """Scope determinism settings to a decorated function or a with block.

    Restore backend flags and environment variables on exit. RNG streams keep
    the state reached inside the scope.
    """
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    cudnn_deterministic = torch.backends.cudnn.deterministic
    cudnn_benchmark = torch.backends.cudnn.benchmark
    environment = {
        name: os.environ.get(name)
        for name in ("CUBLAS_WORKSPACE_CONFIG", "PYTHONHASHSEED")
    }
    try:
        configure_determinism(
            device=device,
            seed=seed,
            deterministic=deterministic,
            parallel_dims=parallel_dims,
        )
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
        torch.backends.cudnn.deterministic = cudnn_deterministic
        torch.backends.cudnn.benchmark = cudnn_benchmark
        for name, value in environment.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
