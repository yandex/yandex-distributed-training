import logging
import subprocess
from typing import NamedTuple, cast

import torch

from ydt_core.device import device_module, device_type

from .color import color
from .metric import Metric, ReduceOp

logger = logging.getLogger(__name__)


# named tuple for passing device memory stats for logging
class DeviceMemStats(NamedTuple):
    max_active_gib: float
    max_active_pct: float
    max_reserved_gib: float
    max_reserved_pct: float
    device_used_gib: float | None
    device_used_pct: float | None
    num_alloc_retries: int
    num_ooms: int


class DeviceMemoryMonitor:
    def __init__(self, device: str):
        self.device = torch.device(device)  # device object

        self.device_name = device_module.get_device_name(self.device)
        self.device_index = device_module.current_device()
        self.device_capacity = device_module.get_device_properties(
            self.device
        ).total_memory
        self.device_capacity_gib = self._to_gib(self.device_capacity)

        device_module.reset_peak_memory_stats()
        device_module.empty_cache()

    def _to_gib(self, memory_in_bytes: int) -> float:
        # NOTE: GiB (gibibyte) is 1024, vs GB is 1000
        _gib_in_bytes = 1024 * 1024 * 1024
        memory_in_gib = memory_in_bytes / _gib_in_bytes
        return memory_in_gib

    def _to_pct(self, memory: int) -> float:
        return 100 * memory / self.device_capacity

    def get_peak_stats(self) -> DeviceMemStats:
        device_info = device_module.memory_stats(self.device)

        max_active = cast("int", device_info.get("active_bytes.all.peak", -1))
        max_active_gib = self._to_gib(max_active)
        max_active_pct = self._to_pct(max_active)

        max_reserved = cast("int", device_info.get("reserved_bytes.all.peak", -1))
        max_reserved_gib = self._to_gib(max_reserved)
        max_reserved_pct = self._to_pct(max_reserved)

        device_used_gib, device_used_pct = None, None
        if device_module is torch.cuda:
            free, total = torch.cuda.mem_get_info(self.device)
            device_used = total - free
            device_used_gib = self._to_gib(device_used)
            device_used_pct = self._to_pct(device_used)

        num_alloc_retries = cast("int", device_info.get("num_alloc_retries", -1))
        num_ooms = cast("int", device_info.get("num_ooms", -1))

        if num_alloc_retries > 0:
            logger.warning(
                f"{num_alloc_retries} {device_type.upper()} memory allocation retries."
            )
        if num_ooms > 0:
            logger.warning(f"{num_ooms} {device_type.upper()} OOM errors thrown.")

        return DeviceMemStats(
            max_active_gib,
            max_active_pct,
            max_reserved_gib,
            max_reserved_pct,
            device_used_gib,
            device_used_pct,
            num_alloc_retries,
            num_ooms,
        )

    def get_metrics(self, peak_stats: DeviceMemStats | None = None) -> list[Metric]:
        (
            max_active_gib,
            max_active_pct,
            max_reserved_gib,
            max_reserved_pct,
            device_used_gib,
            device_used_pct,
            num_alloc_retries,
            num_ooms,
        ) = self.get_peak_stats() if peak_stats is None else peak_stats
        metrics = [
            Metric(
                "max_active(GiB)",
                value=max_active_gib,
                reduce_op=ReduceOp.MAX,
            ),
            Metric(
                "max_active(%)",
                value=max_active_pct,
                reduce_op=ReduceOp.MAX,
            ),
            Metric(
                "max_reserved(GiB)",
                value=max_reserved_gib,
                reduce_op=ReduceOp.MAX,
                short_name="memory",
                format_str="{:5.2f}GiB",
                color=color.turquoise,
            ),
            Metric(
                "max_reserved(%)",
                value=max_reserved_pct,
                reduce_op=ReduceOp.MAX,
            ),
            Metric(
                "num_alloc_retries",
                value=num_alloc_retries,
                reduce_op=ReduceOp.SUM,
            ),
            Metric(
                "num_ooms",
                value=num_ooms,
                reduce_op=ReduceOp.SUM,
            ),
        ]
        if device_used_gib is not None:
            metrics.append(
                Metric(
                    "device_used(GiB)/max",
                    value=device_used_gib,
                    reduce_op=ReduceOp.MAX,
                )
            )
        if device_used_pct is not None:
            metrics.append(
                Metric(
                    "device_used(%)/max",
                    value=device_used_pct,
                    reduce_op=ReduceOp.MAX,
                )
            )
        self.reset()
        return metrics

    def reset(self) -> None:
        device_module.reset_peak_memory_stats()


def build_device_memory_monitor() -> DeviceMemoryMonitor:
    device_memory_monitor = DeviceMemoryMonitor(device_type)
    logger.info(
        f"{device_type.upper()} capacity: {device_memory_monitor.device_name} "
        f"with {device_memory_monitor.device_capacity_gib:.2f}GiB of memory."
    )
    return device_memory_monitor


def _is_b200_or_b300(device_name: str) -> bool:
    # Match B300 as a separate word to avoid including GB300.
    return "B200" in device_name or "B300" in device_name.split()


def get_peak_flops(device_name: str) -> int:  # noqa: PLR0911, PLR0912
    """Return dense BF16 peak FLOPS per GPU."""
    if _is_b200_or_b300(device_name):
        # HGX B200/B300 advertise 36 sparse PFLOPS across 8 GPUs.
        # https://www.nvidia.com/en-us/data-center/hgx/
        return int(2.25e15)

    try:
        # Run the lspci command and capture the output
        result = subprocess.run(
            ["lspci"], check=False, stdout=subprocess.PIPE, text=True
        )
        # Filter the output for lines containing both "NVIDIA" and "H100"
        filtered_lines = [
            line
            for line in result.stdout.splitlines()
            if "NVIDIA" in line and "H100" in line
        ]
        # Join all filtered lines into a single string
        device_name = " ".join(filtered_lines) or device_name
    except FileNotFoundError as e:
        logger.warning(f"Error running lspci: {e}, fallback to use device_name")
    if "A100" in device_name:
        # data from https://www.nvidia.com/en-us/data-center/a100/
        return int(312e12)
    elif "A800" in device_name:
        # data from https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/a800/proviz-a800-40gb-datasheet-nvidia-2819988-r5-web.pdf
        # NOTE: Specifications are one-half lower without sparsity.
        return int(312e12)
    elif "H100" in device_name:
        # data from https://www.nvidia.com/en-us/data-center/h100/
        # NOTE: Specifications are one-half lower without sparsity.
        if "NVL" in device_name:
            return int(835e12)
        elif "PCIe" in device_name:
            return int(756e12)
        else:  # for H100 SXM and other variants
            return int(989e12)
    elif "H200" in device_name:
        # data from https://www.nvidia.com/en-us/data-center/h200/
        return int(989e12)
    elif "MI300X" in device_name or "MI325X" in device_name:
        # MI300X data from https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html
        # MI325X data from https://www.amd.com/en/products/accelerators/instinct/mi300/mi325x.html
        return int(1300e12)
    elif "MI250X" in device_name:
        # data from https://www.amd.com/en/products/accelerators/instinct/mi200/mi250x.html (per GCD)
        return int(191.5e12)
    elif "Data Center GPU Max 1550" in device_name:
        # Also known as Ponte Vecchio (PVC).
        # data from https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-0/intel-xe-gpu-architecture.html
        # Dot Product Accumulate Systolic (DPAS):
        # - Freq: 1300MHz
        # - #ops: 512
        # Full EU mode (i.e. 512 max compute units): 340.8 TFLOPS (BF16)
        # Standard EU mode (i.e. 448 max compute units): 298.2 TFLOPS (BF16)
        max_comp_units = torch.xpu.get_device_properties("xpu").max_compute_units
        return 512 * max_comp_units * 1300 * 10**6
    elif "l40s" in device_name:
        # data from: "https://resources.nvidia.com/en-us-l40s/l40s-datasheet-28413"
        return int(362e12)

    else:  # for other GPU types, assume A100
        logger.warning(f"Peak flops undefined for: {device_name}, fallback to A100")
        return int(312e12)


def get_precision_peak_flops(
    device_name: str, bf16_peak_flops: int
) -> dict[str, int | None]:
    """Preserve the legacy BF16 peak and derive supported dense precision peaks.

    NVIDIA H100/H200/B200/B300 tables give FP8=2*BF16. FP32 GEMMs are assumed to
    run in TF32 and use the BF16 reference peak as an approximation.
    Native FP8 DeepGEMM requires Hopper/Blackwell; an unknown precision peak
    stays None so mixed HFU cannot silently drop that precision's work.
    Sources: https://www.nvidia.com/en-us/data-center/h100/ and
    https://www.nvidia.com/en-us/data-center/hgx/ (sparse figures / 2).
    """
    hopper_blackwell = (
        "H100" in device_name or "H200" in device_name or _is_b200_or_b300(device_name)
    )
    return {
        "bf16": bf16_peak_flops,
        "fp8": 2 * bf16_peak_flops if hopper_blackwell else None,
    }
