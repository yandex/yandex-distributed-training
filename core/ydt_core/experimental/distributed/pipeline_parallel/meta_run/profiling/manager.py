import hashlib
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
from torch.profiler import ProfilerActivity, profile

from ydt_core.experimental.distributed.pipeline_parallel.common import StageType

from .analyzers import ActivationAnalyzer, HybridAnalyzer, MemoryAnalyzer, TimeAnalyzer
from .constants import (
    DEFAULT_OP_NAME_THRESHOLD,
    DEFAULT_TMP_PATH,
    DEFAULT_TOP_OPERATIONS_COUNT,
)
from .errors import ProfilerAnalysisError, SnapshotLoadError
from .reporter import ProfilerReporter
from .types import (
    AllocationRecord,
    GlobalStats,
    Metric,
    OperationStats,
    ProfilerInfo,
    ProfilingKind,
    StageStatistics,
)

if TYPE_CHECKING:
    from types import TracebackType


def _arg_to_key_str(v: Any) -> str:
    """Convert a single constructor arg to a stable, canonical string."""
    if v is None or isinstance(v, (int, float, str, bool)):
        return repr(v)
    if isinstance(v, (list, tuple)):
        inner = ",".join(_arg_to_key_str(x) for x in v)
        return f"{'list' if isinstance(v, list) else 'tuple'}[{inner}]"
    if isinstance(v, dict):
        items = ",".join(
            f"{k}:{_arg_to_key_str(val)}"
            for k, val in sorted(v.items(), key=lambda x: str(x[0]))
        )
        return "{" + items + "}"
    if isinstance(v, type):
        return v.__qualname__
    # DeviceMesh and similar objects with mesh_dim_names/shape
    if hasattr(v, "mesh_dim_names") and hasattr(v, "shape"):
        return f"DeviceMesh({v.mesh_dim_names},{tuple(v.shape)})"
    return f"{type(v).__qualname__}:{v!r}"


def _compute_config_hash(args: Sequence[Any], kwargs: dict[str, Any]) -> str:
    """Return a stable 8-char hex hash of constructor args/kwargs.

    Buckets profiling stats so that instances of the same module class with
    different constructor dimensions (e.g. ``Linear(512, 1024)`` vs
    ``Linear(1024, 4096)``) accumulate into separate entries even though they
    share the same ``fn``.
    """
    parts = [_arg_to_key_str(a) for a in args]
    parts += [f"{k}={_arg_to_key_str(v)}" for k, v in sorted(kwargs.items())]
    raw = "|".join(parts)
    return hashlib.sha256(raw.encode()).hexdigest()[:8]


def compute_module_config_hash(module_meta: Any) -> str:
    """Compute config hash from a :class:`ModuleMeta`'s constructor args/kwargs."""
    hash = _compute_config_hash(
        getattr(module_meta, "args", []),
        getattr(module_meta, "kwargs", {}),
    )
    prefix = "".join(c for c in module_meta.prefix if not c.isdigit())
    return f"{prefix}_{hash}"


class ProfilerManager:
    """Manager for profiling pipeline parallelism execution."""

    def __init__(
        self,
        tmp_path: str = DEFAULT_TMP_PATH,
        op_name_threshold: int = DEFAULT_OP_NAME_THRESHOLD,
    ):
        # Profilers stored per ``(module_id, stage_type)``. ``module_id`` is
        # stable across modes (GATHER_META and PROFILING share the same
        # MetaObjectManager singleton) and is the only identifier we need:
        # stats and dumps are aggregated by ``(fn_str, stage_type, config_hash)``
        # so per-call-site identity collapses anyway. ``stage_id`` is therefore
        # not used inside profiling.
        self.profilers: dict[tuple[str, StageType], ProfilerInfo] = {}
        self._profiling_kind: ProfilingKind = ProfilingKind.MEMORY
        self._iterations_completed: int = 0
        self._total_iterations: int = 1
        # Aggregation key: (fn_str, stage_type, config_hash)
        self._aggregated_global_stats: dict[
            tuple[str, StageType, str], list[GlobalStats]
        ] = {}
        self._aggregated_operation_stats: dict[
            tuple[str, StageType, str], dict[str, OperationStats]
        ] = {}
        self._latest_allocation_records: dict[
            tuple[str, StageType, str], list[AllocationRecord]
        ] = {}
        # CPU-timing state: no torch.profiler objects needed.
        # _cpu_timers_start stores perf_counter() at stage entry.
        # _cpu_iteration_stats accumulates completed timings for the current iteration.
        # CPU timers carry ``(start_time, fn_str, config_hash)``; the
        # (module_id, stage_type) outer key is for storage uniqueness.
        self._cpu_timers_start: dict[tuple[str, StageType], tuple[float, str, str]] = {}
        self._cpu_iteration_stats: dict[
            tuple[str, StageType], tuple[GlobalStats, str, str]
        ] = {}
        self.tmp_path = Path(tmp_path)

        self._persist_artifact: Callable[[Path, Path], None] | None = None

        self.time_analyzer = TimeAnalyzer()
        self.memory_analyzer = MemoryAnalyzer()
        self.hybrid_analyzer = HybridAnalyzer(self.time_analyzer, self.memory_analyzer)
        self.activation_analyzer = ActivationAnalyzer()
        self.reporter = ProfilerReporter(op_name_threshold)
        # Warmup passes discard stats and do not persist artifacts.
        self._dump_artifacts_enabled: bool = True

    def set_artifact_writer(self, writer: Callable[[Path, Path], None] | None) -> None:
        """Set synchronous persistence for a source file and its relative output path."""
        self._persist_artifact = writer

    def begin_pass(
        self,
        kind: ProfilingKind,
        total_iterations: int = 1,
        *,
        dump_artifacts: bool = True,
    ) -> None:
        self._profiling_kind = kind
        self._iterations_completed = 0
        self._total_iterations = max(1, int(total_iterations))
        self._dump_artifacts_enabled = dump_artifacts
        self._aggregated_global_stats.clear()
        self._aggregated_operation_stats.clear()
        self._latest_allocation_records.clear()
        self.clear_profilers()

    # ------------------------------------------------------------------
    # Artifact dumping
    # ------------------------------------------------------------------

    @staticmethod
    def _should_dump(
        key: tuple[str, StageType, str],
        forward_fn_keys: set[tuple[str, str]],
    ) -> bool:
        """Return True if ``key`` should be dumped per the FORWARD/BACKWARD policy.

        * FORWARD and BACKWARD: always dumped.
        * FORWARD_NO_GRAD: dumped only when no FORWARD entry exists for the
          same ``(fn, config_hash)`` pair (acts as a fallback for stages that
          never went through autograd).
        * Other stage types (GRAD_W, etc.): not dumped.
        """
        fn_str, stage_type, config_hash = key
        if stage_type in (StageType.FORWARD, StageType.BACKWARD):
            return True
        if stage_type == StageType.FORWARD_NO_GRAD:
            return (fn_str, config_hash) not in forward_fn_keys
        return False

    @staticmethod
    def _local_rank() -> int:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank()
        return 0

    @staticmethod
    def _sanitize_for_filename(s: str) -> str:
        """Strip ``<function name at 0x...>`` and replace filesystem-unfriendly chars."""
        import re  # noqa: PLC0415

        m = re.match(r"<function (\S+) at 0x[0-9a-fA-F]+>", s)
        if m:
            s = m.group(1)
        return re.sub(r"[^\w.-]", "_", s)

    def _artifact_filename(
        self, key: tuple[str, StageType, str], iter_idx: int, ext: str
    ) -> str:
        agg_id, stage_type, config_hash = key
        rank = self._local_rank()
        return (
            f"{self._sanitize_for_filename(agg_id)}_{stage_type.name}_{config_hash}"
            f"_iter{iter_idx}_rank{rank}.{ext}"
        )

    def _maybe_dump_memory_snapshot(
        self, src_path: str, key: tuple[str, StageType, str], iter_idx: int
    ) -> None:
        if self._persist_artifact is None or not os.path.exists(src_path):
            return
        filename = self._artifact_filename(key, iter_idx, ext="pickle")
        self._persist_artifact(Path(src_path), Path("memory") / filename)

    def _maybe_dump_gpu_trace(
        self, src_path: str | None, key: tuple[str, StageType, str], iter_idx: int
    ) -> None:
        """Persist the chrome trace pre-exported in ``exit_module_profiler``."""
        if (
            self._persist_artifact is None
            or src_path is None
            or not os.path.exists(src_path)
        ):
            return
        filename = self._artifact_filename(key, iter_idx, ext="json")
        self._persist_artifact(Path(src_path), Path("gpu_traces") / filename)

    def _accumulate_iteration_result(
        self,
        key: tuple[str, StageType, str],
        global_stats: GlobalStats,
        operation_stats: list[OperationStats],
        allocation_records: list[AllocationRecord],
    ) -> None:
        self._aggregated_global_stats.setdefault(key, []).append(global_stats)

        op_acc = self._aggregated_operation_stats.setdefault(key, {})
        for op in operation_stats:
            if op.name not in op_acc:
                op_acc[op.name] = OperationStats(
                    name=op.name,
                    count=0,
                    total_time_us=0.0,
                    net_memory_b=0.0,
                    devices=set(),
                )
            agg_op = op_acc[op.name]
            agg_op.count += op.count
            agg_op.total_time_us += op.total_time_us
            agg_op.net_memory_b += op.net_memory_b
            agg_op.devices |= op.devices

        self._latest_allocation_records[key] = allocation_records

    def end_iteration(self) -> None:
        if self._profiling_kind == ProfilingKind.CPU:
            # CPU timing uses wall-clock timers, not torch.profiler objects.
            # Accumulate by the (fn_str, stage_type, config_hash) aggregation key
            # — each module_id of the same fn+config contributes one sample.
            for (_module_id, stage_type), (
                global_stats,
                fn_str,
                config_hash,
            ) in self._cpu_iteration_stats.items():
                self._accumulate_iteration_result(
                    (fn_str, stage_type, config_hash),
                    global_stats=global_stats,
                    operation_stats=[],
                    allocation_records=[],
                )
            self._cpu_iteration_stats.clear()
            self._iterations_completed += 1
            return

        # Use strict equality: ``>=`` would keep reporting "last" after the pass
        # ends (e.g. ``total_iterations=1`` but multiple ``profile_context`` calls),
        # causing artifact dumps on every iteration.
        is_last_iteration = self._iterations_completed + 1 == self._total_iterations
        # Filter dumps: keep FORWARD and BACKWARD; fall back to FORWARD_NO_GRAD
        # only when no FORWARD entry exists for the same (fn, config) pair.
        allow_artifact_dump = self._dump_artifacts_enabled and is_last_iteration
        forward_fn_keys = {
            (pi.fn_str, pi.config_hash)
            for (_mid, st), pi in self.profilers.items()
            if st == StageType.FORWARD
        }
        # Track (fn_str, stage_type, config_hash) we've already dumped this
        # iteration so multiple module_ids of the same fn+config produce one file.
        dumped_fn_keys: set[tuple[str, StageType, str]] = set()
        for (_module_id, stage_type), profiler_info in list(self.profilers.items()):
            fn_str = profiler_info.fn_str
            config_hash = profiler_info.config_hash
            agg_key = (fn_str, stage_type, config_hash)
            should_dump = (
                allow_artifact_dump
                and self._should_dump(agg_key, forward_fn_keys)
                and agg_key not in dumped_fn_keys
            )
            try:
                if self._profiling_kind == ProfilingKind.MEMORY:
                    if not os.path.exists(profiler_info.memory_snapshot_path):
                        continue
                    if should_dump:
                        self._maybe_dump_memory_snapshot(
                            profiler_info.memory_snapshot_path,
                            agg_key,
                            self._iterations_completed,
                        )
                        dumped_fn_keys.add(agg_key)
                    mem_stats, total_allocated_bytes, allocation_records = (
                        self.memory_analyzer.analyze(profiler_info.memory_snapshot_path)
                    )
                    operation_stats = self.hybrid_analyzer._merge_statistics(
                        time_stats={},
                        mem_stats=mem_stats,
                    )
                    global_stats = self.hybrid_analyzer._calculate_global_stats(
                        time_stats={},
                        total_allocated_bytes=total_allocated_bytes,
                        allocation_records=allocation_records,
                    )
                else:
                    if should_dump:
                        self._maybe_dump_gpu_trace(
                            profiler_info.gpu_trace_tmp_path,
                            agg_key,
                            self._iterations_completed,
                        )
                        dumped_fn_keys.add(agg_key)
                    time_stats = self.time_analyzer.analyze(profiler_info.profiler)
                    global_stats = self.hybrid_analyzer._calculate_global_stats(
                        time_stats=time_stats,
                        total_allocated_bytes=0,
                        allocation_records=[],
                    )
                    operation_stats = self.hybrid_analyzer._merge_statistics(
                        time_stats=time_stats,
                        mem_stats={},
                    )
                    allocation_records = []

                self._accumulate_iteration_result(
                    agg_key,
                    global_stats=global_stats,
                    operation_stats=operation_stats,
                    allocation_records=allocation_records,
                )
            finally:
                for tmp in (
                    profiler_info.memory_snapshot_path,
                    profiler_info.gpu_trace_tmp_path,
                ):
                    if tmp and os.path.exists(tmp):
                        try:
                            os.remove(tmp)
                        except OSError:
                            pass
        self.profilers.clear()
        self._iterations_completed += 1

    def print_pass_averages(
        self,
        top_operations_count: int = DEFAULT_TOP_OPERATIONS_COUNT,
        top_allocations_count: int = DEFAULT_TOP_OPERATIONS_COUNT,
    ) -> None:
        if self._iterations_completed <= 0:
            return
        for (
            fn_str,
            stage_type,
            config_hash,
        ), gs_list in self._aggregated_global_stats.items():
            if not gs_list:
                continue
            agg_key = (fn_str, stage_type, config_hash)
            divisor = float(len(gs_list))
            avg_global = sum(gs_list, GlobalStats()) / divisor
            ops = [
                OperationStats(
                    name=op.name,
                    count=round(op.count / divisor),
                    total_time_us=op.total_time_us / divisor,
                    net_memory_b=op.net_memory_b / divisor,
                    devices=op.devices,
                )
                for op in self._aggregated_operation_stats.get(agg_key, {}).values()
            ]

            print(f"\n{'=' * 80}")
            print(
                "Averaged profiler results "
                f"({self._profiling_kind.value}, iterations={self._iterations_completed}) "
                f"for {fn_str} [{config_hash}], {stage_type}"
            )
            print(f"{'=' * 80}")
            self.reporter.print_global_stats(avg_global)
            self.reporter.print_operation_stats(ops, top_operations_count)
            if self._profiling_kind == ProfilingKind.MEMORY:
                self.reporter.print_allocation_lifetimes(
                    self._latest_allocation_records.get(agg_key, []),
                    top_count=top_allocations_count,
                )

    def enter_module_profiler(
        self,
        module_id: str,
        fn_str: str,
        stage_type: StageType,
        config_hash: str = "",
    ) -> bool:
        if self._profiling_kind == ProfilingKind.CPU:
            key = (module_id, stage_type)
            if key in self._cpu_timers_start:
                print(
                    f"Warning: CPU timer already active for {module_id}, {stage_type}"
                )
                return False
            # No cuda sync for CPU profiling: the sync itself adds latency that
            # would contaminate the wall-clock measurement.
            self._cpu_timers_start[key] = (time.perf_counter(), fn_str, config_hash)
            return True

        if not torch.cuda.is_available():
            print(
                "Warning: CUDA not available, profiling will not collect GPU statistics"
            )
            return False
        # Drain pending GPU work before opening the profiling window so that
        # operations from the previous stage don't bleed into this measurement.
        torch.cuda.synchronize()
        key = (module_id, stage_type)
        if key in self.profilers:
            return False
        try:
            activities = [ProfilerActivity.CUDA]
            # if self._profiling_kind == ProfilingKind.GPU:
            #     activities.append(ProfilerActivity.CPU)
            profiler = profile(
                activities=activities, record_shapes=True, with_stack=False
            )
            self.tmp_path.mkdir(exist_ok=True)
            memory_snapshot_path = self.tmp_path / f"{module_id}_{stage_type}.pickle"
            self.profilers[key] = ProfilerInfo(
                profiler=profiler,
                memory_snapshot_path=str(memory_snapshot_path),
                fn_str=fn_str,
                config_hash=config_hash,
            )
            cast("Callable[[], profile]", profiler.__enter__)()
            if self._profiling_kind == ProfilingKind.MEMORY:
                # Per-stage C++ stack symbolization launches addr2line over the
                # full PyTorch/CUDA stack and can dominate or stall large-model
                # meta runs. Python/Torch/Inductor frames retain the allocation
                # attribution used by the memory analyzer and dumped snapshots.
                torch.cuda.memory._record_memory_history(enabled="all", stacks="python")
            return True
        except Exception as e:
            print(f"Error starting profiler for {module_id}, {stage_type}: {e}")
            self.profilers.pop(key, None)
            return False

    def exit_module_profiler(self, module_id: str, stage_type: StageType) -> None:
        key = (module_id, stage_type)

        if self._profiling_kind == ProfilingKind.CPU:
            timer = self._cpu_timers_start.pop(key, None)
            if timer is None:
                print(f"No active CPU timer found for {module_id}, {stage_type}")
                return
            start, fn_str, config_hash = timer
            elapsed_us = (time.perf_counter() - start) * 1e6
            self._cpu_iteration_stats[key] = (
                GlobalStats(total_cpu_time_us=elapsed_us),
                fn_str,
                config_hash,
            )
            return

        if key not in self.profilers:
            print(f"No active profiler found for {module_id}, {stage_type}")
            return
        profiler_info = self.profilers[key]
        try:
            cast(
                "Callable[[type[BaseException] | None, BaseException | None, TracebackType | None], None]",
                profiler_info.profiler.__exit__,
            )(None, None, None)
            # Drain GPU work that was captured in this window before exporting
            # traces or snapshots (not needed for CPU kind, handled above).
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            # Export chrome trace immediately while kineto data is fresh.
            # Deferring to ``end_iteration`` produces ts=0,dur=0 traces because
            # subsequent ``profile()`` instances reset torch's kineto state.
            if self._profiling_kind != ProfilingKind.MEMORY:
                tmp_trace = (
                    self.tmp_path
                    / f"{self._sanitize_for_filename(module_id)}_{stage_type.name}.json"
                )
                try:
                    profiler_info.profiler.export_chrome_trace(str(tmp_trace))
                    profiler_info.gpu_trace_tmp_path = str(tmp_trace)
                except Exception as e:
                    print(f"Failed to export chrome trace for {key}: {e}")
            if (
                torch.cuda.is_available()
                and self._profiling_kind == ProfilingKind.MEMORY
            ):
                cast("Callable[[str], None]", torch.cuda.memory._dump_snapshot)(
                    profiler_info.memory_snapshot_path
                )
                torch.cuda.memory._record_memory_history(enabled=None)
                profiler_info.internal_buffer_size = self.activation_analyzer.analyze(
                    profiler_info.memory_snapshot_path
                )
            else:
                profiler_info.internal_buffer_size = None
        except Exception as e:
            print(f"Error stopping profiler for {module_id}, {stage_type}: {e}")

    def print_profiler_info(
        self,
        top_operations_count: int = DEFAULT_TOP_OPERATIONS_COUNT,
        top_allocations_count: int = DEFAULT_TOP_OPERATIONS_COUNT,
    ) -> None:
        for (module_id, stage_type), profiler_info in list(self.profilers.items()):
            try:
                if not os.path.exists(profiler_info.memory_snapshot_path):
                    print(f"No snapshot file found for {module_id}, {stage_type}")
                    continue
                global_stats, operation_stats, allocation_records = (
                    self.hybrid_analyzer.analyze(
                        profiler_info.profiler, profiler_info.memory_snapshot_path
                    )
                )
                profiler_info.allocation_records = allocation_records
                print(f"\n{'=' * 80}")
                print(f"Profiler results for {module_id}, {stage_type}")
                print(f"{'=' * 80}")
                self.reporter.print_global_stats(global_stats)
                self.reporter.print_operation_stats(
                    operation_stats, top_operations_count
                )
                self.reporter.print_allocation_lifetimes(
                    allocation_records, top_count=top_allocations_count
                )
            except (ProfilerAnalysisError, SnapshotLoadError) as e:
                print(f"Error analyzing profiler for {module_id}, {stage_type}: {e}")
            except Exception as e:
                print(
                    f"Unexpected error analyzing profiler for {module_id}, {stage_type}: {e}"
                )
            finally:
                if os.path.exists(profiler_info.memory_snapshot_path):
                    try:
                        os.remove(profiler_info.memory_snapshot_path)
                        print(
                            f"\nCleaned up temporary file: {profiler_info.memory_snapshot_path}"
                        )
                    except OSError as e:
                        print(
                            f"Error removing temporary file {profiler_info.memory_snapshot_path}: {e}"
                        )

    def clear_profilers(self) -> None:
        for profiler_info in self.profilers.values():
            for path in (
                profiler_info.memory_snapshot_path,
                profiler_info.gpu_trace_tmp_path,
            ):
                if path and os.path.exists(path):
                    try:
                        os.remove(path)
                    except OSError:
                        pass
        self.profilers.clear()
        self._cpu_timers_start.clear()
        self._cpu_iteration_stats.clear()

    def get_pass_averages(
        self,
    ) -> dict[tuple[str, StageType, str], StageStatistics]:
        """Return per-stage :class:`StageStatistics` (mean and std per metric).

        Mean = sum(GlobalStats) / divisor. Std = (sum((mean - gs)**2)) ** 0.5
        per attribute. Returns an empty dict when no iterations have been completed.
        """
        if self._iterations_completed <= 0:
            return {}
        result: dict[tuple[str, StageType, str], StageStatistics] = {}
        is_cpu = self._profiling_kind == ProfilingKind.CPU
        is_gpu = self._profiling_kind == ProfilingKind.GPU
        is_mem = self._profiling_kind == ProfilingKind.MEMORY
        for key, gs_list in self._aggregated_global_stats.items():
            if not gs_list:
                continue
            divisor = float(len(gs_list))
            mean = sum(gs_list, GlobalStats()) / divisor
            std = (
                sum(((mean - gs) ** 2 for gs in gs_list), GlobalStats()) / divisor
            ) ** 0.5
            # Only populate the fields that this profiling kind actually measures.
            # Zeroing the other fields prevents _merge_stats_into from overwriting
            # results from a previous pass (e.g. GPU pass's incidental cpu_dispatch
            # times would otherwise clobber the wall-clock CPU timings).
            stage_statistics = StageStatistics(
                cpu=Metric(mean=mean.total_cpu_time_us, std=std.total_cpu_time_us)
                if is_cpu
                else Metric(0.0, 0.0),
                gpu=Metric(mean=mean.total_gpu_time_us, std=std.total_gpu_time_us)
                if is_gpu
                else Metric(0.0, 0.0),
                allocated_bytes=Metric(
                    mean=mean.total_allocated_bytes, std=std.total_allocated_bytes
                )
                if is_mem
                else Metric(0.0, 0.0),
                persistent_bytes=Metric(
                    mean=mean.persistent_bytes, std=std.persistent_bytes
                )
                if is_mem
                else Metric(0.0, 0.0),
                transient_bytes=Metric(
                    mean=mean.transient_bytes, std=std.transient_bytes
                )
                if is_mem
                else Metric(0.0, 0.0),
                total_allocations=Metric(
                    mean=mean.total_allocations, std=std.total_allocations
                )
                if is_mem
                else Metric(0.0, 0.0),
                transient_allocations=mean.transient_allocations if is_mem else 0,
            )
            result[key] = stage_statistics
        return result

    def get_allocation_records(
        self,
    ) -> dict[tuple[str, StageType, str], list[AllocationRecord]]:
        """Return the latest iteration's allocation records per stage."""
        return dict(self._latest_allocation_records)

    def get_profiler_info(
        self, module_id: str, stage_type: StageType
    ) -> ProfilerInfo | None:
        return self.profilers.get((module_id, stage_type))
