from functools import cache

import torch

from . import _host_delay
from .config import FakeFSDPConfig
from .layout import Collective, estimate_collective_phases
from .rendezvous import CollectiveRendezvous


class CudaDelay:
    def __init__(self, device: torch.device):
        self.device = device

    def calibrate(self) -> None:
        # Initialize native support before any profiled communication is enqueued.
        _host_delay.extension()

    def sleep(self, seconds: float, label: str = "delay") -> None:
        if seconds <= 0:
            return
        _host_delay.sleep(torch.cuda.current_stream(self.device), seconds, label)


@cache
def _calibrated_delay(device: torch.device) -> CudaDelay:
    delay = CudaDelay(device)
    delay.calibrate()
    return delay


class Simulation:
    def __init__(self, device: torch.device, config: FakeFSDPConfig):
        self.device = device
        self.config = config
        self.generator = torch.Generator(device=device).manual_seed(config.seed)
        self.delay = _calibrated_delay(device) if device.type == "cuda" else None
        self.rendezvous: CollectiveRendezvous | None = None

    def simulate(
        self,
        kind: Collective,
        size_bytes: int,
        *,
        async_op: bool = False,
        label: str | None = None,
    ) -> None:
        estimate = estimate_collective_phases(kind, size_bytes, self.config)
        if self.rendezvous is not None:
            self.rendezvous.run(kind, async_op=async_op)
        if self.delay is not None:
            self.delay.sleep(estimate.seconds, f"{kind} ({label})" if label else kind)
