# adopted from https://github.com/pytorch/torchtitan/blob/main/torchtitan/tools/profiling.py
import contextlib
import logging
import os
import pathlib
import time
from collections.abc import Generator
from typing import Literal, Protocol

import attrs
import torch
import tyro
from torch.profiler.profiler import profile

from ydt_core.yt import YTPath

logger = logging.getLogger(__name__)


class ProfProtocol(Protocol):
    step_num: int

    def export_chrome_trace(self, path: str, /) -> None: ...


@attrs.define(slots=False)
class ProfilingConfig:
    path: pathlib.Path | YTPath = tyro.constructors.MISSING_NONPROP
    """Directory to save trace files to."""
    freq: int = 10
    """How often to collect profiling traces, in number of iterations."""
    warmup: int = 3
    active: int = 3
    repeat: int = 1
    skip_first: int = 2
    record_shapes: bool = True
    with_stack: bool = False
    activities: list[Literal["CPU", "CUDA"]] = attrs.field(
        factory=lambda: ["CPU", "CUDA"]
    )
    all_ranks: bool = False

    def __attrs_post_init__(self) -> None:
        if self.freq < self.warmup + self.active:
            raise ValueError(
                f"{self.freq=} should be >= {self.warmup=} + {self.active=}"
            )

    @contextlib.contextmanager
    def context(self, global_step: int) -> Generator[profile, None, None]:
        rank = (
            torch.distributed.get_rank() if torch.distributed.is_initialized() else None
        )

        def trace_handler(prof: ProfProtocol) -> None:
            begin = time.monotonic()
            logger.info(f"Dumping profiler traces at step {prof.step_num}.")

            curr_path = self.path.joinpath("iteration_" + str(prof.step_num))
            curr_path.mkdir(
                exist_ok=True,
                **({"sync": self.all_ranks} if isinstance(curr_path, YTPath) else {}),
            )

            trace_path = curr_path.joinpath(
                (f"rank{rank}_" if rank is not None and self.all_ranks else "")
                + "trace.json",
            )
            with (
                trace_path.write_from_temporary_file()
                if isinstance(trace_path, YTPath)
                else contextlib.nullcontext(trace_path)
            ) as fs_path:
                prof.export_chrome_trace(str(fs_path))

            logger.info(
                f"Finished dumping profiler traces in {time.monotonic() - begin:.2f} seconds."
            )

        logger.info(f"Profiling active. Traces will be saved at {self.path}.")

        self.path.mkdir(exist_ok=True)

        wait = self.freq - (self.active + self.warmup)
        if "CUDA" in self.activities and torch.cuda.is_available():
            os.environ.setdefault("TEARDOWN_CUPTI", "1")

        with torch.profiler.profile(
            activities=[
                {
                    "CPU": torch.profiler.ProfilerActivity.CPU,
                    "CUDA": torch.profiler.ProfilerActivity.CUDA,
                }[activity]
                for activity in self.activities
            ],
            schedule=torch.profiler.schedule(
                wait=wait,
                warmup=self.warmup,
                active=self.active,
                repeat=self.repeat,
                skip_first=self.skip_first,
            ),
            on_trace_ready=(
                trace_handler if rank is None or self.all_ranks or rank == 0 else None
            ),
            record_shapes=self.record_shapes,
            with_stack=self.with_stack,
        ) as profiler:
            profiler.step_num = global_step
            yield profiler
