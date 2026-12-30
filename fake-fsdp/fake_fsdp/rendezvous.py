import socket
from typing import Literal
from weakref import WeakKeyDictionary, WeakValueDictionary

import torch
import torch.distributed as dist

from .layout import Collective


class CollectiveRendezvous:
    """Reusable physical-group collectives, independent of synthetic model storage."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        device: torch.device,
        backend: Literal["nccl", "yccl"],
    ) -> None:
        if device.type != "cuda" or dist.get_backend(group) != "nccl":
            raise ValueError(
                "Real FakeFSDP collectives require a CUDA NCCL process group"
            )
        self.group = group
        self.backend = backend
        self.handle = None
        self.group_size = group.size()
        self.reduce_elements_per_rank = 8 if backend == "yccl" else 1
        self.buffers: tuple[torch.Tensor, ...] = ()
        self.event: torch.cuda.Event | None = None
        if self.group_size == 1:
            return
        if backend == "yccl":
            import yccl

            with torch.cuda.device(device):
                hosts: list[str | None] = [None] * self.group_size
                dist.all_gather_object(hosts, socket.gethostname(), group=group)
                host = hosts[group.rank()]
                intra_color = list(dict.fromkeys(hosts)).index(host)
                inter_color = hosts[: group.rank()].count(host)
                self.handle = yccl.Handle(
                    pg=group, inter_color=inter_color, intra_color=intra_color
                )
                self.handle.enable_profiling()
                self.gather_input = self.handle.add_all_gather_input_buffer(1)
                self.gather_output = self.handle.add_all_gather_output_buffer(
                    self.group_size
                )
                # YCCL requires each reduce-scatter shard to contain a multiple of eight BF16 values.
                self.reduce_input = self.handle.add_reduce_scatter_buffer(
                    8 * self.group_size
                )
                self.buffers = (
                    self.gather_input,
                    self.gather_output,
                    self.reduce_input,
                )
        else:
            self.gather_input = torch.zeros(1, dtype=torch.bfloat16, device=device)
            self.gather_output = torch.empty(
                self.group_size, dtype=torch.bfloat16, device=device
            )
            self.reduce_input = torch.zeros(
                self.group_size, dtype=torch.bfloat16, device=device
            )
            self.reduce_output = torch.empty(1, dtype=torch.bfloat16, device=device)
            self.buffers = (
                self.gather_input,
                self.gather_output,
                self.reduce_input,
                self.reduce_output,
            )
        self.gather_input.zero_()
        self.reduce_input.zero_()
        self.event = torch.cuda.current_stream(device).record_event()

    def run(self, kind: Collective, *, async_op: bool = False) -> None:
        if self.group_size == 1:
            return
        stream = torch.cuda.current_stream(self.gather_input.device)
        # Unshard can use different streams. Serialize only reuse of the tiny buffers.
        if self.event is not None:
            stream.wait_event(self.event)
        with torch.profiler.record_function(
            f"FakeFSDP::rendezvous::{self.backend}::{kind}"
        ):
            if self.handle is not None:
                if kind == "all_gather":
                    self.handle.all_gather(self.gather_input, self.gather_output)
                else:
                    self.handle.reduce_scatter(self.reduce_input)
            elif kind == "all_gather":
                work = dist.all_gather_into_tensor(
                    self.gather_output,
                    self.gather_input,
                    group=self.group,
                    async_op=async_op,
                )
                if work is not None:
                    work.wait()
            else:
                work = dist.reduce_scatter_tensor(
                    self.reduce_output,
                    self.reduce_input,
                    group=self.group,
                    op=dist.ReduceOp.SUM,
                    async_op=async_op,
                )
                if work is not None:
                    work.wait()
        self.event = stream.record_event()


_rendezvous_by_scope: WeakKeyDictionary[
    object,
    WeakValueDictionary[
        tuple[dist.ProcessGroup, torch.device, str], CollectiveRendezvous
    ],
] = WeakKeyDictionary()


def get_collective_rendezvous(
    group: dist.ProcessGroup,
    device: torch.device,
    backend: Literal["nccl", "yccl"],
    *,
    scope: object,
) -> CollectiveRendezvous:
    # Separate models must not suspend each other's YCCL handles.
    rendezvous_by_group = _rendezvous_by_scope.setdefault(scope, WeakValueDictionary())
    key = (group, device, backend)
    rendezvous = rendezvous_by_group.get(key)
    if rendezvous is None:
        rendezvous = CollectiveRendezvous(group, device, backend)
        rendezvous_by_group[key] = rendezvous
    return rendezvous
