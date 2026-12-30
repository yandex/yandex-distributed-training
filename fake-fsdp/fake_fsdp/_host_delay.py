import atexit
from functools import cache
from pathlib import Path
from typing import Any

import torch


@cache
def extension():
    from torch.utils.cpp_extension import load

    return load(
        name="fake_fsdp_host_delay",
        sources=[str(Path(__file__).with_suffix(".cpp"))],
        extra_cflags=["-O2", "-std=c++20"],
        extra_ldflags=["-lcuda"],
        with_cuda=True,
    )


_workers: dict[torch.cuda.Stream, Any] = {}


def sleep(stream: torch.cuda.Stream, seconds: float, label: str = "delay") -> None:
    with torch.cuda.device(stream.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("FakeFSDP CPU delay does not support CUDA graph capture")
        worker = _workers.get(stream)
        if worker is None:
            worker = extension().StreamDelay(stream.device.index, stream.cuda_stream)
            _workers[stream] = worker
        worker.sleep(seconds, label)


def close() -> None:
    workers = list(_workers.items())
    _workers.clear()
    error = None
    for stream, worker in workers:
        try:
            with torch.cuda.device(stream.device):
                worker.close()
        except Exception as exception:
            error = error or exception
    if error is not None:
        raise error


atexit.register(close)
