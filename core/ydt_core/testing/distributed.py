import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.multiprocessing as mp

from ydt_core.distributed.init import init_distributed


def _run_test(
    rank: int,
    world_size: int,
    func: Callable,  # type: ignore[type-arg]
    func_args: tuple[Any],
    func_kwargs: dict[str, Any],
    init_file: str,
) -> None:
    init_distributed(
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        func(*func_args, **func_kwargs)
    finally:
        torch.distributed.destroy_process_group()


def run_distributed_test[**P](
    func: Callable[P, None],
    world_size: int,
    *args: P.args,
    **kwargs: P.kwargs,
) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        init_file = str(Path(tmp_dir) / "dist_init")
        mp.start_processes(  # type: ignore[attr-defined,no-untyped-call]
            _run_test,
            args=(
                world_size,
                func,
                args,
                kwargs,
                init_file,
            ),
            nprocs=world_size,
        )
