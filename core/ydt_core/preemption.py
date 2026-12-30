from collections.abc import Callable
from typing import Protocol

import attrs
import torch
import torch.distributed as dist

from ydt_core.device import device_type
from ydt_core.registry import Registry


class PreemptionHandler(Protocol):
    def is_requested(self) -> bool:
        """Check whether training should stop at the current step."""
        ...

    def request_restart(self) -> None:
        """Tell the scheduler that the job is ready to restart."""
        ...


preemption_registry = Registry[Callable[[], PreemptionHandler]](
    entry_point_group="ydt.preemption"
)


class NoopPreemptionHandler:
    def is_requested(self) -> bool:
        return False

    def request_restart(self) -> None:
        pass


def _any_rank(requested: bool) -> bool:
    device = "cpu" if dist.get_backend() == "gloo" else device_type
    flag = torch.tensor(requested, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


@attrs.frozen
class _DistributedPreemptionHandler:
    local: PreemptionHandler

    def is_requested(self) -> bool:
        return _any_rank(self.local.is_requested())

    def request_restart(self) -> None:
        # A different rank may still be draining checkpoint uploads in close().
        dist.barrier()
        self.local.request_restart()


def build_preemption_handler() -> PreemptionHandler:
    factory = preemption_registry.default
    if factory is None:
        return NoopPreemptionHandler()
    handler = factory()
    # Agree once on whether to poll. Only some ranks may see a scheduler.
    if (
        dist.is_initialized()
        and dist.get_world_size() > 1
        and _any_rank(not isinstance(handler, NoopPreemptionHandler))
    ):
        return _DistributedPreemptionHandler(handler)
    return handler
