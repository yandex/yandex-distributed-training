from .constants import DEFAULT_OP_NAME_THRESHOLD, DEFAULT_TOP_OPERATIONS_COUNT
from .types import AllocationRecord, GlobalStats, OperationStats


class ProfilerReporter:
    """Reporter for profiler analysis results."""

    def __init__(self, op_name_threshold: int = DEFAULT_OP_NAME_THRESHOLD):
        self.op_name_threshold = op_name_threshold

    def print_global_stats(self, global_stats: GlobalStats) -> None:
        print("\n--- Global Performance Statistics ---")
        if global_stats.get_total_time_us() > 0:
            print(
                f"Total CPU Time:      {global_stats.total_cpu_time_us / 1e3:.2f} ms ({global_stats.get_cpu_ratio():.2f}%)"
            )
            print(
                f"Total GPU Time:      {global_stats.total_gpu_time_us / 1e3:.2f} ms ({global_stats.get_gpu_ratio():.2f}%)"
            )
            print(
                f"Total Communication: {global_stats.total_comm_time_us / 1e3:.2f} ms ({global_stats.get_comm_ratio():.2f}%)"
            )
            print("-" * 35)
            print(f"Grand Total Time:    {global_stats.get_total_time_ms():.2f} ms")

        if global_stats.total_allocated_bytes > 0:
            print(
                f"\nTotal CUDA Memory Allocated: {global_stats.total_allocated_bytes / (1024):.2f} KB"
            )
            print(
                f"Total Allocations: {global_stats.total_allocations} "
                f"(transient: {global_stats.transient_allocations}, "
                f"cross-stage: {global_stats.total_allocations - global_stats.transient_allocations})"
            )
        else:
            print(
                "\nNOTE: CUDA memory stats were not available in this version's profiler summary."
            )
        print("\n" + "=" * 80 + "\n")

    def print_operation_stats(
        self,
        operation_stats: list[OperationStats],
        top_count: int = DEFAULT_TOP_OPERATIONS_COUNT,
    ) -> None:
        print(f"--- Per-Operation Statistics (Top {top_count} by Total Time) ---")
        sorted_ops = sorted(
            operation_stats, key=lambda x: x.total_time_us, reverse=True
        )
        header = f"{'Operation':<45} | {'Count':>8} | {'Time (ms)':>12} | {'Net Memory (MB)':>16} | {'Devices'}"
        print(header)
        print("-" * len(header))
        for stats in sorted_ops[:top_count]:
            op_name_short = self._truncate_op_name(stats.name)
            devices_str = ", ".join(sorted(d.value for d in stats.devices))
            print(
                f"{op_name_short:<45} | {stats.count:>8} | {stats.get_time_ms():>12.3f} | "
                f"{stats.get_memory_mb():>16.2f} | {devices_str}"
            )

    def print_allocation_lifetimes(
        self, allocation_records: list[AllocationRecord], top_count: int = 20
    ) -> None:
        if not allocation_records:
            print("\n--- Allocation Lifetimes ---")
            print("No allocation records found.")
            return
        print(f"\n--- Allocation Lifetimes (Top {top_count} by Size) ---")
        header = (
            f"{'Address':>18} | {'Size (KB)':>10} | {'Alloc t(us)':>12} | "
            f"{'Free t(us)':>12} | {'Transient':>10} | {'Op'}"
        )
        print(header)
        print("-" * len(header))
        sorted_records = sorted(
            allocation_records, key=lambda r: r.size_bytes, reverse=True
        )
        for record in sorted_records[:top_count]:
            alloc_t = (
                f"{record.alloc_time_us:.1f}"
                if record.alloc_time_us is not None
                else "n/a"
            )
            free_t = (
                f"{record.free_time_us:.1f}"
                if record.free_time_us is not None
                else "n/a"
            )
            print(
                f"{record.addr:>18} | {record.size_bytes / 1024:>10.2f} | {alloc_t:>12} | "
                f"{free_t:>12} | {record.is_transient!s:>10} | {record.op_name}"
            )

    def _truncate_op_name(self, op_name: str) -> str:
        return (
            (op_name[:42] + "...") if len(op_name) > self.op_name_threshold else op_name
        )
