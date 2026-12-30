import pickle
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Any, TypedDict

from torch.autograd.profiler_util import FunctionEventAvg
from torch.profiler import profile

from .errors import ProfilerAnalysisError, SnapshotLoadError
from .types import AllocationRecord, DeviceType, GlobalStats, OperationStats


class BaseProfilerAnalyzer[**P, R](ABC):
    """Abstract base class for profiler analyzers."""

    @abstractmethod
    def analyze(self, *args: P.args, **kwargs: P.kwargs) -> R:
        """Analyze profiler data."""
        raise NotImplementedError


class TimeStats(TypedDict):
    count: int
    cpu_us: float
    gpu_us: float
    comm_us: float
    devices: set[DeviceType]


class TimeAnalyzer(BaseProfilerAnalyzer[[profile], dict[str, TimeStats]]):
    """Analyzer for time statistics from profiler data."""

    def analyze(self, prof: profile) -> dict[str, TimeStats]:
        try:
            time_stats: defaultdict[str, TimeStats] = defaultdict(
                lambda: {
                    "count": 0,
                    "cpu_us": 0,
                    "gpu_us": 0,
                    "comm_us": 0,
                    "devices": set(),
                }
            )
            events = prof.key_averages(group_by_input_shape=False)
            for event in events:
                op_name = event.key
                cpu_time = self._get_cpu_time(event)
                cuda_time = self._get_cuda_time(event)
                is_comm_op = self._is_communication_op(op_name)
                if is_comm_op:
                    time_stats[op_name]["comm_us"] += cpu_time + cuda_time
                    time_stats[op_name]["devices"].add(DeviceType.COMMUNICATION)
                else:
                    time_stats[op_name]["cpu_us"] += cpu_time
                    time_stats[op_name]["gpu_us"] += cuda_time
                    if cpu_time > 0:
                        time_stats[op_name]["devices"].add(DeviceType.CPU)
                    if cuda_time > 0:
                        time_stats[op_name]["devices"].add(DeviceType.GPU)
                time_stats[op_name]["count"] = event.count
            return time_stats
        except Exception as e:
            raise ProfilerAnalysisError(
                f"Failed to analyze time statistics: {e}"
            ) from e

    def _get_cpu_time(self, event: FunctionEventAvg) -> float:
        # Prefer ``self_*`` variants: they exclude time spent in child events,
        # so summing across ``key_averages()`` gives each kernel exactly once
        # even when the profiler records both parent CPU ops and their CUDA
        # children.
        if hasattr(event, "self_cpu_time_total"):
            return float(event.self_cpu_time_total)
        if hasattr(event, "cpu_time_total"):
            return float(event.cpu_time_total)
        if hasattr(event, "cpu_time"):
            return float(event.cpu_time)
        return 0

    def _get_cuda_time(self, event: FunctionEventAvg) -> float:
        # See ``_get_cpu_time``: ``self_device_time_total`` excludes child
        # events, preventing double-counting when summing across keys.
        if hasattr(event, "self_device_time_total"):
            return float(event.self_device_time_total)
        if hasattr(event, "device_time_total"):
            return float(event.device_time_total)
        if hasattr(event, "self_cuda_time_total"):
            return float(event.self_cuda_time_total)
        if hasattr(event, "cuda_time_total"):
            return float(event.cuda_time_total)
        if hasattr(event, "cuda_time"):
            return float(event.cuda_time)
        return 0

    def _is_communication_op(self, op_name: str) -> bool:
        op_name_lower = op_name.lower()
        return "memcpy" in op_name_lower or "memset" in op_name_lower


class MemoryAnalyzer(
    BaseProfilerAnalyzer[[str], tuple[dict[str, int], int, list[AllocationRecord]]]
):
    """Analyzer for memory statistics from snapshot files."""

    def analyze(
        self, snapshot_path: str
    ) -> tuple[dict[str, int], int, list[AllocationRecord]]:
        mem_stats_bytes: defaultdict[str, int] = defaultdict(int)
        total_allocated_bytes = 0
        allocation_records: list[AllocationRecord] = []
        try:
            with open(snapshot_path, "rb") as f:
                snapshot_obj = pickle.load(f)
                snapshot = snapshot_obj.get("device_traces", [])
        except (FileNotFoundError, pickle.UnpicklingError, KeyError) as e:
            raise SnapshotLoadError(
                f"Could not load or parse memory snapshot '{snapshot_path}': {e}"
            ) from e
        if (
            not snapshot
            or not isinstance(snapshot, list)
            or len(snapshot) == 0
            or not isinstance(snapshot[0], list)
        ):
            return mem_stats_bytes, total_allocated_bytes, allocation_records

        open_allocations_by_addr: dict[int, list[AllocationRecord]] = defaultdict(list)
        for event in snapshot[0]:
            size_bytes = event.get("size", 0)
            action = event.get("action", "")
            addr = event.get("addr")
            event_time_us = self._get_event_time_us(event)
            if action == "alloc" and size_bytes > 0 and addr is not None:
                total_allocated_bytes += size_bytes
                op_name = self._get_operation_from_trace(event.get("trace", []))
                mem_stats_bytes[op_name] += size_bytes
                record = AllocationRecord(
                    addr=int(addr),
                    size_bytes=int(size_bytes),
                    op_name=op_name,
                    alloc_time_us=event_time_us,
                    free_time_us=None,
                    is_transient=False,
                )
                open_allocations_by_addr[int(addr)].append(record)
                allocation_records.append(record)
                continue
            if (
                action in {"free_requested", "free_completed", "free"}
                and addr is not None
            ):
                records = open_allocations_by_addr.get(int(addr), [])
                if records:
                    record = records.pop(0)
                    record.free_time_us = event_time_us
                    record.is_transient = True
                    if not records:
                        open_allocations_by_addr.pop(int(addr), None)
        return mem_stats_bytes, total_allocated_bytes, allocation_records

    def _get_event_time_us(self, event: dict[str, Any]) -> float | None:
        for key in ("time_us", "time", "ts", "timestamp", "t"):
            value = event.get(key)
            if isinstance(value, (int, float)):
                return float(value)
        return None

    def _get_operation_from_trace(self, trace: list[tuple[str, int, str]]) -> str:
        for frame in reversed(trace):
            func_name = frame[2]
            if (
                "caching_allocator" in func_name
                or "empty" in func_name
                or func_name.startswith("_")
            ):
                continue
            if "aten::" in func_name or "autograd::" in func_name:
                return func_name
        return trace[-1][2] if trace else "unknown"


class HybridAnalyzer(
    BaseProfilerAnalyzer[
        [profile, str], tuple[GlobalStats, list[OperationStats], list[AllocationRecord]]
    ]
):
    """Analyzer that combines time and memory statistics."""

    def __init__(self, time_analyzer: TimeAnalyzer, memory_analyzer: MemoryAnalyzer):
        self.time_analyzer = time_analyzer
        self.memory_analyzer = memory_analyzer

    def analyze(
        self, prof: profile, snapshot_path: str
    ) -> tuple[GlobalStats, list[OperationStats], list[AllocationRecord]]:
        time_stats = self.time_analyzer.analyze(prof)
        mem_stats, total_allocated_bytes, allocation_records = (
            self.memory_analyzer.analyze(snapshot_path)
        )
        global_stats = self._calculate_global_stats(
            time_stats, total_allocated_bytes, allocation_records
        )
        operation_stats = self._merge_statistics(time_stats, mem_stats)
        return global_stats, operation_stats, allocation_records

    def _calculate_global_stats(
        self,
        time_stats: dict[str, TimeStats],
        total_allocated_bytes: int,
        allocation_records: list[AllocationRecord],
    ) -> GlobalStats:
        total_cpu_us = sum(v["cpu_us"] for v in time_stats.values())
        total_gpu_us = sum(v["gpu_us"] for v in time_stats.values())
        total_comm_us = sum(v["comm_us"] for v in time_stats.values())
        return GlobalStats(
            total_cpu_time_us=total_cpu_us,
            total_gpu_time_us=total_gpu_us,
            total_comm_time_us=total_comm_us,
            total_allocated_bytes=total_allocated_bytes,
            persistent_bytes=sum(
                r.size_bytes for r in allocation_records if not r.is_transient
            ),
            transient_bytes=sum(
                r.size_bytes for r in allocation_records if r.is_transient
            ),
            total_allocations=len(allocation_records),
            transient_allocations=sum(1 for r in allocation_records if r.is_transient),
        )

    def _merge_statistics(
        self, time_stats: dict[str, TimeStats], mem_stats: dict[str, int]
    ) -> list[OperationStats]:
        op_stats_list = []
        all_op_names = set(time_stats.keys()) | set(mem_stats.keys())
        for op_name in all_op_names:
            ts: TimeStats = time_stats.get(
                op_name,
                {
                    "count": 1,
                    "cpu_us": 0,
                    "gpu_us": 0,
                    "comm_us": 0,
                    "devices": {DeviceType.UNKNOWN},
                },
            )
            ms_b = mem_stats.get(op_name, 0)
            op_stats = OperationStats(
                name=op_name,
                count=ts.get("count", 1),
                total_time_us=ts.get("cpu_us", 0)
                + ts.get("gpu_us", 0)
                + ts.get("comm_us", 0),
                net_memory_b=ms_b,
                devices=ts.get("devices", {DeviceType.UNKNOWN}),
            )
            op_stats_list.append(op_stats)
        return op_stats_list


class ActivationAnalyzer(BaseProfilerAnalyzer[[str], int | None]):
    """Analyzer for internal activations in memory snapshots."""

    def analyze(self, snapshot_path: str) -> int | None:
        try:
            with open(snapshot_path, "rb") as f:
                snapshot = pickle.load(f)
        except (UnicodeDecodeError, pickle.UnpicklingError, EOFError, OSError) as e:
            print(f"Error reading or parsing snapshot file: {e}, {snapshot_path}")
            return None

        device_traces = snapshot.get("device_traces", [])
        if (
            not device_traces
            or not isinstance(device_traces, list)
            or len(device_traces) == 0
            or not isinstance(device_traces[0], list)
        ):
            print("Could not find a list of events at 'device_traces[0]'.")
            return None

        events = device_traces[0]
        allocations = {}
        freed_addrs = set()
        for event in events:
            action = event.get("action")
            addr = event.get("addr")
            if action is None or addr is None:
                continue
            if action == "alloc":
                allocations[addr] = event
            elif action == "free_requested":
                freed_addrs.add(addr)
        transient_addresses = freed_addrs.intersection(allocations.keys())
        if not transient_addresses:
            return 0
        transient_allocations = [allocations[addr] for addr in transient_addresses]
        transient_allocations.sort(key=lambda x: x["size"], reverse=True)
        sizes_in_bytes: list[int] = []
        for alloc_event in transient_allocations:
            addr = alloc_event["addr"]
            sizes_in_bytes.append(alloc_event["size"])
        return sum(sizes_in_bytes)
