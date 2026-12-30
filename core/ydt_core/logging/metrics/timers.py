# adopted from https://github.com/huggingface/nanotron/blob/main/src/nanotron/logging/timers.py
import contextlib
import functools
import time
import types
from collections.abc import Callable, Generator, MutableMapping
from copy import copy as shallow_copy
from copy import deepcopy
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Literal, cast, overload

import torch

from ydt_core.distributed.activation_checkpointing import unwrap_module

from .color import color
from .metric import Metric, ReduceOp


class TimerType(Enum):
    CPU = "cpu"  # Regular CPU timer (uses time.time())
    CUDA = "cuda"  # CUDA-aware timer (uses CUDA events)


@dataclass
class TimerRecord:
    """Records timing information for a single timer.

    By default, uses CUDA events for timing GPU operations, which provides more accurate
    measurements of GPU execution time without forcing CPU-GPU synchronization.

    For CPU-only operations, you can use CPU-based timing by specifying timer_type=TimerType.CPU.
    """

    name: str
    timer_type: TimerType
    cuda_sync: bool = (
        False  # Option to add CUDA synchronization for more accurate timings
    )

    def __post_init__(self) -> None:
        self.start_time = 0.0
        self.end_time = 0.0
        self.running = False
        self.call_count = 0

        # For CPU timers we still track total_time
        self._cpu_times: list[float] = []

        # CUDA specific fields
        self._current_start_event: torch.cuda.Event | None = None
        self._cuda_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

    def __deepcopy__(self, memo: MutableMapping[int, Any]) -> "TimerRecord":
        self_copy = shallow_copy(self)
        self_copy._cuda_events = shallow_copy(self._cuda_events)
        memo[id(self)] = self_copy
        return self_copy

    def __enter__(self) -> "TimerRecord":
        """Context manager support: Start the timer when entering a context."""
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> Literal[False]:
        """Context manager support: End the timer when exiting a context."""
        self.end()
        return False  # Don't suppress exceptions

    def start(self) -> None:
        """Start the timer."""
        if self.running:
            raise RuntimeError(f"Timer '{self.name}' is already running.")

        # Synchronize before starting timing if requested
        if self.cuda_sync:
            torch.cuda.synchronize()

        if self.timer_type == TimerType.CUDA:
            # Create a new start event - we'll create the end event when end() is called
            self._current_start_event = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
            self._current_start_event.record()
        else:
            self.start_time = time.time()

        self.running = True

    def end(self) -> None:
        """End the timer, but don't compute elapsed time yet."""
        if not self.running:
            raise RuntimeError(f"Timer '{self.name}' isn't running.")

        # Synchronize before ending timing if requested
        if self.cuda_sync:
            torch.cuda.synchronize()

        if self.timer_type == TimerType.CUDA:
            # Create and record an end event
            end_event = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
            end_event.record()

            # Store the start/end event pair for later querying
            assert self._current_start_event is not None
            self._cuda_events.append((self._current_start_event, end_event))
            self._current_start_event = None
        else:
            self.end_time = time.time()
            self._cpu_times.append(self.end_time - self.start_time)

        self.call_count += 1
        self.running = False

    def reset(self) -> None:
        """Reset the timer."""
        self.start_time = 0.0
        self.end_time = 0.0
        self.running = False
        self.call_count = 0
        self._cpu_times = []
        self._cuda_events = []
        self._current_start_event = None

    @property
    def last_time(self) -> float:
        if self.running:
            raise RuntimeError(f"Timer '{self.name}' is still running.")
        if self.timer_type == TimerType.CPU:
            return self.end_time - self.start_time
        elif self.timer_type == TimerType.CUDA:
            return cast(
                "float",
                self._cuda_events[-1][1].elapsed_time(self._cuda_events[-1][0]) / 1000,
            )
        return 0.0

    @classmethod
    def _min_time[TimerRecordT: "TimerRecord"](
        cls, timer_record: TimerRecordT
    ) -> float:
        """Get min time in seconds across all calls.

        Warning: For CUDA timers, this will synchronize all events!
        """
        if timer_record.running:
            raise RuntimeError(f"Timer '{timer_record.name}' is still running.")
        if timer_record.timer_type == TimerType.CPU:
            times = timer_record._cpu_times
        elif timer_record.timer_type == TimerType.CUDA:
            times = []
            for start_event, end_event in timer_record._cuda_events:
                end_event.synchronize()  # Make sure the event is complete
                times.append(start_event.elapsed_time(end_event) / 1000.0)
        return min(times)

    @overload
    def min_time(self, *, async_op: Literal[False] = ...) -> float: ...
    @overload
    def min_time(
        self, *, async_op: Literal[True] = ..., copy: bool = ...
    ) -> Callable[[], float]: ...
    def min_time(
        self, *, async_op: bool = False, copy: bool = True
    ) -> float | Callable[[], float]:
        return (
            functools.partial(self._min_time, deepcopy(self) if copy else self)
            if async_op
            else self._min_time(self)
        )

    @classmethod
    def _max_time[TimerRecordT: "TimerRecord"](
        cls, timer_record: TimerRecordT
    ) -> float:
        """Get max time in seconds across all calls.

        Warning: For CUDA timers, this will synchronize all events!
        """
        if timer_record.running:
            raise RuntimeError(f"Timer '{timer_record.name}' is still running.")
        if timer_record.timer_type == TimerType.CPU:
            times = timer_record._cpu_times
        elif timer_record.timer_type == TimerType.CUDA:
            times = []
            for start_event, end_event in timer_record._cuda_events:
                end_event.synchronize()  # Make sure the event is complete
                times.append(start_event.elapsed_time(end_event) / 1000.0)
        return max(times)

    @overload
    def max_time(self, *, async_op: Literal[False] = ...) -> float: ...
    @overload
    def max_time(
        self, *, async_op: Literal[True] = ..., copy: bool = ...
    ) -> Callable[[], float]: ...
    def max_time(
        self, *, async_op: bool = False, copy: bool = True
    ) -> float | Callable[[], float]:
        return (
            functools.partial(self._max_time, deepcopy(self) if copy else self)
            if async_op
            else self._max_time(self)
        )

    @classmethod
    def _total_time[TimerRecordT: "TimerRecord"](
        cls, timer_record: TimerRecordT
    ) -> float:
        """Get total time in seconds across all calls.

        Warning: For CUDA timers, this will synchronize all events!
        """
        if timer_record.running:
            raise RuntimeError(f"Timer '{timer_record.name}' is still running.")
        if timer_record.timer_type == TimerType.CPU:
            times = timer_record._cpu_times
        elif timer_record.timer_type == TimerType.CUDA:
            times = []
            for start_event, end_event in timer_record._cuda_events:
                end_event.synchronize()  # Make sure the event is complete
                times.append(start_event.elapsed_time(end_event) / 1000.0)
        return sum(times)

    @overload
    def total_time(self, *, async_op: Literal[False] = ...) -> float: ...
    @overload
    def total_time(
        self, *, async_op: Literal[True] = ..., copy: bool = ...
    ) -> Callable[[], float]: ...
    def total_time(
        self, *, async_op: bool = False, copy: bool = True
    ) -> float | Callable[[], float]:
        return (
            functools.partial(self._total_time, deepcopy(self) if copy else self)
            if async_op
            else self._total_time(self)
        )

    @classmethod
    def _average_time[TimerRecordT: "TimerRecord"](
        cls, timer_record: TimerRecordT
    ) -> float:
        """Get average time per call in seconds.

        Warning: For CUDA timers, this will synchronize all events!
        """
        if timer_record.running:
            raise RuntimeError(f"Timer '{timer_record.name}' is still running.")
        if timer_record.call_count == 0:
            average_time = 0.0
        else:
            average_time = timer_record.total_time() / timer_record.call_count
        return average_time

    @overload
    def average_time(self, *, async_op: Literal[False] = ...) -> float: ...
    @overload
    def average_time(
        self, *, async_op: Literal[True] = ..., copy: bool = ...
    ) -> Callable[[], float]: ...
    def average_time(
        self, *, async_op: bool = False, copy: bool = True
    ) -> float | Callable[[], float]:
        return (
            functools.partial(self._average_time, deepcopy(self) if copy else self)
            if async_op
            else self._average_time(self)
        )

    @classmethod
    def _percent_of_total_time[TimerRecordT: "TimerRecord"](
        cls, timer_record: TimerRecordT, total_time: float | Callable[[], float]
    ) -> float:
        return (
            100
            * timer_record.total_time()
            / (total_time() if callable(total_time) else total_time)
        )

    @overload
    def percent_of_total_time(
        self, total_time: float | Callable[[], float], *, async_op: Literal[False] = ...
    ) -> float: ...
    @overload
    def percent_of_total_time(
        self,
        total_time: float | Callable[[], float],
        *,
        async_op: Literal[True] = ...,
        copy: bool = ...,
    ) -> Callable[[], float]: ...
    def percent_of_total_time(
        self,
        total_time: float | Callable[[], float],
        *,
        async_op: bool = False,
        copy: bool = True,
    ) -> float | Callable[[], float]:
        return (
            functools.partial(
                self._percent_of_total_time,
                deepcopy(self) if copy else self,
                total_time,
            )
            if async_op
            else self._percent_of_total_time(self, total_time)
        )

    @classmethod
    def _tps[TimerRecordT: "TimerRecord"](
        cls, timer_record: TimerRecordT, num_tokens: int | float
    ) -> float:
        """Get tokens per second."""
        if timer_record.running:
            raise RuntimeError(f"Timer '{timer_record.name}' is still running.")
        return num_tokens / timer_record.total_time()

    @overload
    def tps(
        self, num_tokens: int | float, *, async_op: Literal[False] = ...
    ) -> float: ...
    @overload
    def tps(
        self,
        num_tokens: int | float,
        *,
        async_op: Literal[True] = ...,
        copy: bool = ...,
    ) -> Callable[[], float]: ...
    def tps(
        self, num_tokens: int | float, *, async_op: bool = False, copy: bool = True
    ) -> float | Callable[[], float]:
        return (
            functools.partial(
                self._tps, deepcopy(self) if copy else self, num_tokens=num_tokens
            )
            if async_op
            else self._tps(self, num_tokens=num_tokens)
        )

    @classmethod
    def _tflops[TimerRecordT: "TimerRecord"](
        cls,
        timer_record: TimerRecordT,
        num_flops: int | float,
    ) -> float:
        if timer_record.running:
            raise RuntimeError(f"Timer '{timer_record.name}' is still running.")
        return num_flops / timer_record.total_time() / 1e12

    @overload
    def tflops(
        self,
        *,
        num_flops: int | float,
        async_op: Literal[False] = ...,
    ) -> float: ...
    @overload
    def tflops(
        self,
        *,
        num_flops: int | float,
        async_op: Literal[True] = ...,
        copy: bool = ...,
    ) -> Callable[[], float]: ...
    def tflops(
        self,
        *,
        num_flops: int | float,
        async_op: bool = False,
        copy: bool = False,
    ) -> float | Callable[[], float]:
        """Return total FLOPs divided by elapsed seconds and 1e12."""
        return (
            functools.partial(self._tflops, deepcopy(self) if copy else self, num_flops)
            if async_op
            else self._tflops(self, num_flops)
        )

    @classmethod
    def _flop_utilization[TimerRecordT: "TimerRecord"](
        cls,
        timer_record: TimerRecordT,
        num_flops: int | float,
        gpu_peak_flops: float,
    ) -> float:
        if timer_record.running:
            raise RuntimeError(f"Timer '{timer_record.name}' is still running.")
        return 100 * num_flops / timer_record.total_time() / gpu_peak_flops

    @overload
    def mfu(
        self,
        *,
        num_flops: int | float,
        gpu_peak_flops: float,
        async_op: Literal[False] = ...,
    ) -> float: ...
    @overload
    def mfu(
        self,
        *,
        num_flops: int | float,
        gpu_peak_flops: float,
        async_op: Literal[True] = ...,
        copy: bool = ...,
    ) -> Callable[[], float]: ...
    def mfu(
        self,
        *,
        num_flops: int | float,
        gpu_peak_flops: float,
        async_op: bool = False,
        copy: bool = True,
    ) -> float | Callable[[], float]:
        """Return 100*F/(time*per-GPU peak).

        F must describe the same timed interval and per-device normalization.
        Use canonical forward/backward work and the BF16 reference peak. The
        model numerator excludes optimizer work, implementation reconstruction,
        checkpoint replay and communication. Execution work belongs to hfu().
        """
        if gpu_peak_flops is None or gpu_peak_flops <= 0:
            raise ValueError("MFU requires a positive gpu_peak_flops")
        return (
            functools.partial(
                self._flop_utilization,
                deepcopy(self) if copy else self,
                num_flops,
                gpu_peak_flops,
            )
            if async_op
            else self._flop_utilization(self, num_flops, gpu_peak_flops)
        )

    @overload
    def hfu(
        self,
        num_flops: int | float,
        gpu_peak_flops: float,
        *,
        async_op: Literal[False] = ...,
    ) -> float: ...
    @overload
    def hfu(
        self,
        num_flops: int | float,
        gpu_peak_flops: float,
        *,
        async_op: Literal[True] = ...,
        copy: bool = ...,
    ) -> Callable[[], float]: ...
    def hfu(
        self,
        num_flops: int | float,
        gpu_peak_flops: float,
        *,
        async_op: bool = False,
        copy: bool = True,
    ) -> float | Callable[[], float]:
        """Return model execution HFU, including backward reconstruction and replay.

        For mixed precision, use the effective peak F_total/sum(F_dtype/P_dtype).
        Optimizer work is excluded; elapsed time covers the full training step.
        The completed-step numerator is captured before deferred timer reads.
        """
        if gpu_peak_flops <= 0:
            raise ValueError("HFU requires a positive gpu_peak_flops")
        return (
            functools.partial(
                self._flop_utilization,
                deepcopy(self) if copy else self,
                num_flops,
                gpu_peak_flops,
            )
            if async_op
            else self._flop_utilization(self, num_flops, gpu_peak_flops)
        )

    def get_metrics(
        self,
        total_time: float | Callable[[], float] | None = None,
        num_tokens: int | float | None = None,
        gpu_peak_flops: float | None = None,
        copy: bool = True,
        *,
        num_flops: int | float | None = None,
        hardware_num_flops: int | float | None = None,
        hardware_peak_flops: float | None = None,
        with_short_names: bool = False,
    ) -> list[Metric]:
        if copy and self.call_count == 0:
            return []
        return [
            *(
                (
                    Metric(
                        "throughput(tps)",
                        value=self.tps(num_tokens, async_op=True, copy=copy),
                        short_name="tps" if with_short_names else None,
                        format_str=lambda value: f"{round(value):,}",
                        color=color.blue,
                    ),
                )
                if num_tokens is not None
                else ()
            ),
            Metric(
                "total(s)",
                value=self.total_time(async_op=True, copy=copy),
                short_name="time/step" if with_short_names else None,
                format_str="{:.2f}s",
                color=color.blue,
            ),
            *(
                (
                    Metric(
                        "total(%)",
                        value=self.percent_of_total_time(
                            total_time, async_op=True, copy=copy
                        ),
                    ),
                )
                if total_time is not None
                else ()
            ),
            Metric(
                "avg(s)",
                value=self.average_time(async_op=True, copy=copy),
            ),
            Metric(
                "min(s)",
                value=self.min_time(async_op=True, copy=copy),
                reduce_op=ReduceOp.MIN,
            ),
            Metric(
                "max(s)",
                value=self.max_time(async_op=True, copy=copy),
                reduce_op=ReduceOp.MAX,
            ),
            *(
                (
                    Metric(
                        "tflops",
                        self.tflops(num_flops=num_flops, async_op=True, copy=copy),
                        short_name="tflops" if with_short_names else None,
                        format_str="{:,.2f}",
                        color=color.cyan,
                    ),
                )
                if num_flops is not None
                else ()
            ),
            *(
                (
                    Metric(
                        "mfu(%)",
                        self.mfu(
                            num_flops=num_flops,
                            gpu_peak_flops=gpu_peak_flops,
                            async_op=True,
                            copy=copy,
                        ),
                        short_name="mfu" if with_short_names else None,
                        format_str="{:.2f}%",
                        color=color.magenta,
                    ),
                )
                if (num_flops is not None and gpu_peak_flops is not None)
                else ()
            ),
            *(
                (
                    Metric(
                        "hardware_tflops",
                        self.tflops(
                            num_flops=hardware_num_flops, async_op=True, copy=copy
                        ),
                        short_name="hardware_tflops" if with_short_names else None,
                        format_str="{:,.2f}",
                        color=color.cyan,
                    ),
                )
                if hardware_num_flops is not None
                else ()
            ),
            *(
                (
                    Metric(
                        "hfu(%)",
                        self.hfu(
                            hardware_num_flops,
                            hardware_peak_flops,
                            async_op=True,
                            copy=copy,
                        ),
                        short_name="hfu" if with_short_names else None,
                        format_str="{:.2f}%",
                        color=color.magenta,
                    ),
                )
                if hardware_num_flops is not None and hardware_peak_flops is not None
                else ()
            ),
        ]


class Timers:
    """A collection of timers for tracking execution time in YDT.

    By default, timers use CUDA events for timing GPU operations, which provides several benefits:
    1. More accurate measurement of GPU execution time
    2. Reduced need for explicit CUDA synchronization
    3. Lower overhead compared to CPU-based timing with synchronization
    4. Better performance monitoring for distributed training

    For CPU-only operations, you can still use CPU-based timing by specifying timer_type=TimerType.CPU.
    """

    def __init__(self) -> None:
        self._timers: dict[str, TimerRecord] = {}

    def __call__(
        self,
        name: str,
        timer_type: TimerType,
        cuda_sync: bool = False,
        gpu_peak_flops: float | None = None,
    ) -> TimerRecord:
        """Get or create a timer by name.

        Can be used as:
        - Context manager: `with timers("name"): ...`
        - Direct call: `timers("name").start()`

        Args:
            name: Name of the timer
            gpu_peak_flops: Peak GPU flops for the model
            timer_type: Type of timer, either TimerType.CPU (default) or TimerType.CUDA
            cuda_sync: Whether to perform torch.cuda.synchronize() for more accurate CUDA timing.
                       Default is False to avoid unnecessary synchronization overhead.

        Raises:
            ValueError: If a timer with the same name already exists with different settings
        """
        timer = TimerRecord(name=name, timer_type=timer_type, cuda_sync=cuda_sync)
        if name not in self._timers:
            self._timers[name] = timer
            return timer
        if (existing_timer := self._timers[name]) != timer:
            raise ValueError(
                f"""Timer '{name}' already exists with different settings.
                Existing: {existing_timer}
                New: {timer}
                """
            )
        return existing_timer

    def reset_all(self) -> None:
        """Reset all timers."""
        for timer in self._timers.values():
            timer.reset()

    def reset(self, name: str) -> None:
        """Reset a specific timer."""
        if name in self._timers:
            self._timers[name].reset()

    def get_metrics(
        self,
        total_time: float | Callable[[], float],
        num_tokens: int | float | None = None,
        gpu_peak_flops: float | None = None,
        names: list[str] | None = None,
        exclude: list[str] | None = None,
        *,
        num_flops: int | float | None = None,
    ) -> list[Metric]:
        """Get metrics for all timers."""
        if names is None:
            timers = {
                name: timer for name, timer in self._timers.items() if not timer.running
            }
        else:
            timers = {name: self._timers[name] for name in names}
        return [
            replace(metric, name=f"{name}/{metric.name}")
            for name, timer in timers.items()
            if exclude is None or name not in exclude
            for metric in timer.get_metrics(
                total_time, num_tokens, gpu_peak_flops, num_flops=num_flops
            )
        ]


class TimersMixin(torch.nn.Module):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._timers: Timers = Timers()
        self._timers_enabled = False

    def create_timer(self, name: str) -> contextlib.nullcontext[None] | TimerRecord:
        if not self._timers_enabled or torch.compiler.is_compiling():
            return contextlib.nullcontext()
        return self._timers(name=name, timer_type=TimerType.CUDA)

    def reset_timers(self) -> None:
        self._timers.reset_all()
        for child in self.children():
            if not isinstance(child := unwrap_module(child), TimersMixin):
                continue
            child.reset_timers()

    def get_timers(self) -> dict[str, TimerRecord]:
        return {
            **self._timers._timers,
            **{
                f"{child_name.replace('.', '/')}/{tag}": timer
                for child_name, child in self.named_children()
                if isinstance(unwrapped_child := unwrap_module(child), TimersMixin)
                for tag, timer in unwrapped_child.get_timers().items()
            },
        }

    def get_timer_metrics(
        self, total_time: float | Callable[[], float]
    ) -> list[Metric]:
        return [
            replace(metric, name=f"{tag}/{metric.name}")
            for tag, timer in self.get_timers().items()
            for metric in timer.get_metrics(total_time)
        ]

    @contextlib.contextmanager
    def enable_timers(self, enable: bool = True) -> Generator[None, None, None]:
        enabled = self._timers_enabled
        self._timers_enabled = enable
        with contextlib.ExitStack() as stack:
            for child in self.children():
                if not isinstance(child := unwrap_module(child), TimersMixin):
                    continue
                stack.enter_context(child.enable_timers(enable))
            yield
        self._timers_enabled = enabled
