# adopted from https://github.com/pytorch/torchtitan/blob/main/torchtitan/tools/profiling.py
import contextlib
import logging
import pathlib
import pickle
import time
import warnings
from collections.abc import Callable
from types import TracebackType
from typing import TYPE_CHECKING, Self
from warnings import warn

import attrs
import torch
import tyro
from torch.profiler import ProfilerAction

from ydt_core.yt import YTPath

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Generator

# how much memory allocation/free ops to record in memory snapshots
MEMORY_SNAPSHOT_MAX_ENTRIES = 1_000_000


@attrs.define(slots=False)
class MemorySnapshotConfig:
    path: pathlib.Path | YTPath = tyro.constructors.MISSING_NONPROP
    """Directory to save memory snapshot files to."""
    freq: int = 2
    """How often to take a memory snapshot, in number of iterations."""
    active: int = attrs.field(default=2)
    repeat: int = 1
    all_ranks: bool = False

    @active.validator
    def validate_active(self, attribute: "attrs.Attribute[int]", value: int) -> None:
        if value > self.freq:
            raise ValueError(
                f"Memory snapshot frequency ({self.freq}) must be greater than"
                f" the number of iterations to record ({value})."
            )

    @contextlib.contextmanager
    def context(
        self, *, global_step: int = 0
    ) -> "Generator[MemoryProfiler, None, None]":
        rank = (
            torch.distributed.get_rank() if torch.distributed.is_initialized() else None
        )

        logger.info(f"Memory profiler active. Snapshots will be saved at {self.path}.")

        self.path.mkdir(exist_ok=True)

        wait = self.freq - self.active
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            schedule = torch.profiler.schedule(
                wait=wait,
                warmup=0,
                active=self.active,
                repeat=self.repeat,
            )
        with MemoryProfiler(
            schedule=schedule,
            path=self.path,
            rank=rank,
            all_ranks=self.all_ranks,
        ) as profiler:
            profiler.step_num = global_step
            yield profiler


class MemoryProfiler:
    def __init__(
        self,
        *,
        schedule: Callable[[int], ProfilerAction],
        path: pathlib.Path | YTPath,
        rank: int | None,
        all_ranks: bool,
    ):
        self.schedule = schedule
        self.path = path
        self.rank: int | None = rank
        self.all_ranks = all_ranks

        self.step_num = 0
        self.current_action: ProfilerAction | None = self.schedule(self.step_num)

        self.action_map: dict[
            tuple[ProfilerAction | None, ProfilerAction | None],
            list[Callable[[], None]],
        ] = {
            # key is (prev_action, current_action), value is action list corresponding to the state pair.
            (ProfilerAction.NONE, ProfilerAction.NONE): [],
            (ProfilerAction.NONE, ProfilerAction.RECORD): [
                self.start_trace,
            ],
            (ProfilerAction.NONE, ProfilerAction.RECORD_AND_SAVE): [
                self.start_trace,
            ],
            (ProfilerAction.RECORD, ProfilerAction.NONE): [
                lambda: warn(
                    "Incorrect schedule: RECORD followed by NONE", stacklevel=2
                ),
                self.stop_trace,
            ],
            (ProfilerAction.RECORD, ProfilerAction.RECORD): [],
            (ProfilerAction.RECORD, ProfilerAction.RECORD_AND_SAVE): [],
            (ProfilerAction.RECORD_AND_SAVE, ProfilerAction.NONE): [
                *(
                    (self.trace_ready,)
                    if rank is None or all_ranks or rank == 0
                    else ()
                ),
                self.stop_trace,
            ],
            (ProfilerAction.RECORD_AND_SAVE, ProfilerAction.RECORD): [
                *(
                    (self.trace_ready,)
                    if rank is None or all_ranks or rank == 0
                    else ()
                ),
                self.stop_trace,
                self.start_trace,
            ],
            (ProfilerAction.RECORD_AND_SAVE, ProfilerAction.RECORD_AND_SAVE): [
                *(
                    (self.trace_ready,)
                    if rank is None or all_ranks or rank == 0
                    else ()
                ),
                self.stop_trace,
                self.start_trace,
            ],
            # used for exit action
            (ProfilerAction.RECORD, None): [
                *(
                    (self.trace_ready,)
                    if rank is None or all_ranks or rank == 0
                    else ()
                ),
                self.stop_trace,
            ],
            (ProfilerAction.RECORD_AND_SAVE, None): [
                *(
                    (self.trace_ready,)
                    if rank is None or all_ranks or rank == 0
                    else ()
                ),
                self.stop_trace,
            ],
        }

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if (
            exc_val is None
            or isinstance(exc_val, torch.OutOfMemoryError)
            or (
                isinstance(exc_val, RuntimeError)
                and (exc_val.args[0] == "Triton Error [CUDA]: out of memory")
            )
        ):
            self.stop()

    def start(self) -> None:
        self._transit_action(ProfilerAction.NONE, self.current_action)

    def stop(self) -> None:
        self._transit_action(self.current_action, None)

    def step(self) -> None:
        prev_action = self.current_action
        self.step_num += 1
        self.current_action = self.schedule(self.step_num)
        self._transit_action(prev_action, self.current_action)

    def _transit_action(
        self,
        prev_action: ProfilerAction | None,
        current_action: ProfilerAction | None,
    ) -> None:
        action_list = self.action_map.get((prev_action, current_action))
        if action_list:
            for action in action_list:
                action()

    def start_trace(self) -> None:
        torch.cuda.memory._record_memory_history(
            max_entries=MEMORY_SNAPSHOT_MAX_ENTRIES
        )

    def stop_trace(self) -> None:
        torch.cuda.memory._record_memory_history(None)

    def trace_ready(self) -> None:
        begin = time.monotonic()
        curr_step = self.step_num
        dir_name = f"iteration_{curr_step}"
        logger.info(f"Dumping memory snapshot at step {curr_step}.")

        curr_path = self.path.joinpath(dir_name)
        curr_path.mkdir(
            exist_ok=True,
            **({"sync": self.all_ranks} if isinstance(curr_path, YTPath) else {}),
        )

        snapshot_path = curr_path.joinpath(
            (f"rank{self.rank}_" if self.rank is not None and self.all_ranks else "")
            + "memory_snapshot.pickle",
        )
        with (
            snapshot_path.write_from_stream("wb")
            if isinstance(snapshot_path, YTPath)
            else open(snapshot_path, "wb")
        ) as f:
            pickle.dump(torch.cuda.memory._snapshot(), f)

        logger.info(
            f"Finished dumping memory snapshot in {time.monotonic() - begin:.2f} seconds."
        )
