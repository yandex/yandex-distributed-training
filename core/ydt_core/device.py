# adopted from https://github.com/pytorch/torchtitan/blob/main/torchtitan/tools/utils.py
from typing import Any, Protocol

import torch
from torch._utils import _get_available_device_type, _get_device_module


def has_cuda_capability(major: int, minor: int) -> bool:
    return torch.cuda.is_available() and (
        torch.cuda.get_device_capability() >= (major, minor)
    )


def is_hopper() -> bool:
    return has_cuda_capability(9, 0) and not has_cuda_capability(10, 0)


def is_blackwell() -> bool:
    return has_cuda_capability(10, 0)


class DevicePropertiesProtocol(Protocol):
    total_memory: int


class DeviceModuleProtocol(Protocol):
    def get_device_name(self, device: torch.device) -> str: ...

    def current_device(self) -> int: ...

    def get_device_properties(
        self, device: torch.device
    ) -> DevicePropertiesProtocol: ...

    def memory_stats(self, device: torch.device) -> dict[str, Any]: ...

    def reset_peak_memory_stats(self) -> None: ...

    def empty_cache(self) -> None: ...

    def synchronize(self) -> None: ...

    def set_device(self, device: torch.device) -> None: ...


def get_device_info() -> tuple[str, DeviceModuleProtocol]:
    device_type = _get_available_device_type() or "cpu"  # type: ignore[no-untyped-call]
    device_module = _get_device_module(device_type)  # default device_module:torch.cuda
    return device_type, device_module


device_type, device_module = get_device_info()
