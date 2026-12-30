from dataclasses import dataclass
from enum import Enum

from torch.profiler import profile


class DeviceType(Enum):
    """Enumeration for device types used in profiling."""

    CPU = "CPU"
    GPU = "GPU"
    COMMUNICATION = "Communication"
    UNKNOWN = "unknown"


class ProfilingKind(Enum):
    MEMORY = "memory"
    CPU = "cpu"
    GPU = "gpu"


@dataclass
class OperationStats:
    """Data class to store operation statistics."""

    name: str
    count: int
    total_time_us: float
    net_memory_b: float
    devices: set[DeviceType]

    def get_time_ms(self) -> float:
        """Get total time in milliseconds."""
        return self.total_time_us / 1e3

    def get_memory_mb(self) -> float:
        """Get memory usage in megabytes."""
        return self.net_memory_b / (1024 * 1024)


@dataclass
class Metric:
    """Holds standard statistical distribution values."""

    mean: float
    std: float


@dataclass
class StageStatistics:
    cpu: Metric
    gpu: Metric
    allocated_bytes: Metric
    persistent_bytes: Metric
    transient_bytes: Metric
    total_allocations: Metric
    transient_allocations: int


@dataclass
class GlobalStats:
    """Data class to store global performance statistics."""

    total_cpu_time_us: float = 0.0
    total_gpu_time_us: float = 0.0
    total_comm_time_us: float = 0.0
    total_allocated_bytes: float = 0.0
    persistent_bytes: float = 0.0
    transient_bytes: float = 0.0
    total_allocations: int = 0
    transient_allocations: int = 0

    def __add__(self, other: "GlobalStats") -> "GlobalStats":
        """Element-wise sum of corresponding attributes."""
        return GlobalStats(
            total_cpu_time_us=self.total_cpu_time_us + other.total_cpu_time_us,
            total_gpu_time_us=self.total_gpu_time_us + other.total_gpu_time_us,
            total_comm_time_us=self.total_comm_time_us + other.total_comm_time_us,
            total_allocated_bytes=self.total_allocated_bytes
            + other.total_allocated_bytes,
            persistent_bytes=self.persistent_bytes + other.persistent_bytes,
            transient_bytes=self.transient_bytes + other.transient_bytes,
            total_allocations=self.total_allocations + other.total_allocations,
            transient_allocations=self.transient_allocations
            + other.transient_allocations,
        )

    def __sub__(self, other: "GlobalStats") -> "GlobalStats":
        """Element-wise difference of corresponding attributes."""
        return GlobalStats(
            total_cpu_time_us=self.total_cpu_time_us - other.total_cpu_time_us,
            total_gpu_time_us=self.total_gpu_time_us - other.total_gpu_time_us,
            total_comm_time_us=self.total_comm_time_us - other.total_comm_time_us,
            total_allocated_bytes=self.total_allocated_bytes
            - other.total_allocated_bytes,
            persistent_bytes=self.persistent_bytes - other.persistent_bytes,
            transient_bytes=self.transient_bytes - other.transient_bytes,
            total_allocations=self.total_allocations - other.total_allocations,
            transient_allocations=self.transient_allocations
            - other.transient_allocations,
        )

    def __mul__(self, other: int | float) -> "GlobalStats":
        """Multiply each attribute by a scalar."""
        return GlobalStats(
            total_cpu_time_us=self.total_cpu_time_us * other,
            total_gpu_time_us=self.total_gpu_time_us * other,
            total_comm_time_us=self.total_comm_time_us * other,
            total_allocated_bytes=self.total_allocated_bytes * other,
            persistent_bytes=self.persistent_bytes * other,
            transient_bytes=self.transient_bytes * other,
            total_allocations=int(self.total_allocations * other),
            transient_allocations=int(self.transient_allocations * other),
        )

    def __truediv__(self, other: int | float) -> "GlobalStats":
        """Divide each attribute by a scalar."""
        return GlobalStats(
            total_cpu_time_us=self.total_cpu_time_us / other,
            total_gpu_time_us=self.total_gpu_time_us / other,
            total_comm_time_us=self.total_comm_time_us / other,
            total_allocated_bytes=self.total_allocated_bytes / other,
            persistent_bytes=self.persistent_bytes / other,
            transient_bytes=self.transient_bytes / other,
            total_allocations=int(self.total_allocations / other),
            transient_allocations=int(self.transient_allocations / other),
        )

    def __pow__(self, exponent: int | float) -> "GlobalStats":
        """Raise each attribute to the given power (e.g. 2 for squared, 0.5 for sqrt)."""
        return GlobalStats(
            total_cpu_time_us=self.total_cpu_time_us**exponent,
            total_gpu_time_us=self.total_gpu_time_us**exponent,
            total_comm_time_us=self.total_comm_time_us**exponent,
            total_allocated_bytes=self.total_allocated_bytes**exponent,
            persistent_bytes=self.persistent_bytes**exponent,
            transient_bytes=self.transient_bytes**exponent,
            total_allocations=self.total_allocations
            ** exponent,  # float when exponent=0.5
            transient_allocations=self.transient_allocations**exponent,
        )

    def get_total_time_us(self) -> float:
        """Get total time in microseconds."""
        return self.total_cpu_time_us + self.total_gpu_time_us + self.total_comm_time_us

    def get_total_time_ms(self) -> float:
        """Get total time in milliseconds."""
        return self.get_total_time_us() / 1e3

    def get_cpu_ratio(self) -> float:
        """Get CPU time ratio as percentage."""
        total = self.get_total_time_us()
        return (self.total_cpu_time_us / total) * 100 if total > 0 else 0.0

    def get_gpu_ratio(self) -> float:
        """Get GPU time ratio as percentage."""
        total = self.get_total_time_us()
        return (self.total_gpu_time_us / total) * 100 if total > 0 else 0.0

    def get_comm_ratio(self) -> float:
        """Get communication time ratio as percentage."""
        total = self.get_total_time_us()
        return (self.total_comm_time_us / total) * 100 if total > 0 else 0.0


@dataclass
class AllocationRecord:
    """Lifecycle information for a single allocation."""

    addr: int
    size_bytes: int
    op_name: str
    alloc_time_us: float | None
    free_time_us: float | None
    is_transient: bool


@dataclass
class ProfilerInfo:
    """Data class to store profiler information.

    ``fn_str`` + ``config_hash`` form the aggregation key; ``self.profilers``
    is keyed by ``(module_id, stage_type)`` for storage uniqueness, but
    per-iteration statistics and dumps are aggregated/deduped via the
    ``(fn_str, stage_type, config_hash)`` 3-tuple so that instances of the
    same class with different constructor dimensions accumulate separately.

    ``gpu_trace_tmp_path`` is set in ``exit_module_profiler`` after immediate
    chrome-trace export — exporting later (e.g. in ``end_iteration``) yields
    zero-ts/zero-dur traces because torch's kineto state is reset by
    subsequent ``profile()`` instances.
    """

    profiler: profile
    memory_snapshot_path: str
    fn_str: str = ""
    config_hash: str = ""
    gpu_trace_tmp_path: str | None = None
    internal_buffer_size: int | None = None
    allocation_records: list[AllocationRecord] | None = None
