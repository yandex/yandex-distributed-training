from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.profiler import record_function

from .instance import TensorInstance


@dataclass(frozen=True)
class DynamicShapeRoute:
    key: tuple[str, int]
    ndim: int
    producer: int
    consumers: tuple[int, ...]


@dataclass
class _ShapeTransfer:
    key: tuple[str, int]
    peer: int
    work: dist.Work
    tensor: torch.Tensor


class DynamicShapeManager:
    """Resolve scheduled dynamic shapes over tagged Gloo point-to-point routes.

    Receives are posted before GPU schedule execution, but only on ranks whose
    first use of a dynamic group is a receive. The producing rank sends the shape
    only to those consumers. Tags come from the canonical route order shared by
    every PP rank, so independent groups cannot be mismatched by issue order.
    """

    def __init__(
        self,
        dynamic_group_instances: dict[tuple[str, int], list[TensorInstance]],
        *,
        gloo_pp_group: dist.ProcessGroup | None = None,
        pp_rank: int = 0,
        ordered_groups: list[DynamicShapeRoute] | None = None,
    ) -> None:
        self.dynamic_group_instances = dynamic_group_instances
        # Shapes are tiny, CPU-known integer vectors, so they are transferred over
        # the gloo (CPU) PP group. This never touches a CUDA stream or NCCL, so it
        # is fully decoupled from the compute / YaFSDP / YCCL GPU choreography.
        self.gloo_pp_group = gloo_pp_group
        self.pp_rank = pp_rank
        # Canonical route order determines the Gloo tag for each dynamic group.
        self.ordered_groups = ordered_groups or []
        route_keys = [route.key for route in self.ordered_groups]
        if len(set(route_keys)) != len(route_keys):
            raise ValueError("Dynamic-shape routes contain duplicate keys")
        for route in self.ordered_groups:
            if route.producer in route.consumers:
                raise ValueError(
                    f"Dynamic-shape route {route.key!r} sends from rank "
                    f"{route.producer} to itself"
                )
            if len(set(route.consumers)) != len(route.consumers):
                raise ValueError(
                    f"Dynamic-shape route {route.key!r} contains duplicate consumers"
                )
        self.ndim_by_key = {route.key: route.ndim for route in self.ordered_groups}
        self.producer_by_key = {
            route.key: route.producer for route in self.ordered_groups
        }
        self.route_by_key = {route.key: route for route in self.ordered_groups}
        # Track every key we may broadcast (global order) or hold locally.
        self._all_keys = set(self.ndim_by_key) | set(dynamic_group_instances)
        self.group_registered = dict.fromkeys(self._all_keys, False)
        self._registered_by: dict[tuple[str, int], str] = {}
        # Consumer side: group_key -> posted receive and its live CPU buffer.
        self._pending: dict[tuple[str, int], _ShapeTransfer] = {}
        # Producer side: keep buffers alive until their asynchronous sends finish.
        self._inflight: list[_ShapeTransfer] = []
        self._failed = False

    def _set_local_shape(self, group_key: tuple[str, int], shape: torch.Size) -> None:
        for tensor_instance in self.dynamic_group_instances.get(group_key, []):
            tensor_instance.set_shape(shape)

    def _local_shape(self, group_key: tuple[str, int]) -> torch.Size:
        instances = self.dynamic_group_instances.get(group_key, [])
        return instances[0].shape if instances else torch.Size()

    def register_dynamic_group_shape(
        self,
        group_key: tuple[str, int],
        shape: torch.Size,
        *,
        source: str | None = None,
    ) -> None:
        """Record the shape locally and send it on this group's producer rank."""
        if self.group_registered.get(group_key, False):
            registered_shape = self._local_shape(group_key)
            if registered_shape != shape:
                raise ValueError(
                    f"Dynamic group {group_key!r} produced inconsistent runtime "
                    f"shapes: registered {tuple(registered_shape)} by "
                    f"{self._registered_by.get(group_key, '<unknown>')}, got "
                    f"{tuple(shape)} from {source or '<unknown>'}"
                )
            return
        shape = torch.Size(shape)
        self._set_local_shape(group_key, shape)
        self.group_registered[group_key] = True
        self._registered_by[group_key] = source or "<unknown>"
        route = self.route_by_key.get(group_key)
        producer = route.producer if route is not None else 0
        if self.pp_rank == producer and self.gloo_pp_group is not None:
            if route is None:
                return
            self._retire_completed_sends()
            ndim = route.ndim
            tensor = torch.tensor(list(shape)[:ndim], dtype=torch.int32)
            tag = self.ordered_groups.index(route)
            for peer in route.consumers:
                work = dist.isend(
                    tensor, group_dst=peer, group=self.gloo_pp_group, tag=tag
                )
                assert work is not None
                self._inflight.append(_ShapeTransfer(group_key, peer, work, tensor))

    def _retire_completed_sends(self) -> None:
        self._inflight = [
            transfer for transfer in self._inflight if not transfer.work.is_completed()
        ]

    def post_receives(self) -> None:
        """Post this rank's scheduled dynamic-shape receives up front."""
        if self.gloo_pp_group is None:
            return
        for tag, route in enumerate(self.ordered_groups):
            if self.pp_rank not in route.consumers:
                continue
            tensor = torch.empty(route.ndim, dtype=torch.int32)
            work = dist.irecv(
                tensor,
                group_src=route.producer,
                group=self.gloo_pp_group,
                tag=tag,
            )
            assert work is not None
            self._pending[route.key] = _ShapeTransfer(
                route.key, route.producer, work, tensor
            )

    def ensure_shape(self, group_key: tuple[str, int]) -> torch.Size:
        """Resolve a group's shape, blocking on its scheduled receive if needed."""
        if self.group_registered.get(group_key, False):
            return self._local_shape(group_key)
        pending = self._pending.pop(group_key, None)
        if pending is None:
            # No broadcast posted (e.g. PP disabled): fall back to static shape.
            return self._local_shape(group_key)
        work, tensor = pending.work, pending.tensor
        # Host-block until this CPU broadcast completes, then read the value.
        work.wait()
        shape = torch.Size(tensor.tolist())
        self._set_local_shape(group_key, shape)
        self.group_registered[group_key] = True
        return shape

    def finish_iteration(self) -> None:
        """Complete all scheduled transfers and reject unused receives."""
        if self._failed:
            raise RuntimeError(
                "DynamicShapeManager cannot finish after schedule execution failed"
            )
        with record_function("dynamic_shape.wait_sends"):
            for transfer in self._inflight:
                transfer.work.wait()
        self._inflight = []

        unconsumed = tuple(self._pending)
        with record_function("dynamic_shape.wait_unconsumed_receives"):
            for transfer in self._pending.values():
                transfer.work.wait()
        self._pending = {}
        if unconsumed:
            raise RuntimeError(
                f"Dynamic-shape routes were posted but never consumed: {unconsumed!r}"
            )

    def abort_iteration(self) -> None:
        """Make the manager terminal while retaining buffers for outstanding Works.

        PyTorch's Gloo Work has no cancellation API. Waiting here is unsafe when
        a peer failed before posting its matching operation, while dropping the
        CPU tensors would invalidate buffers still owned by Gloo. Keep them alive
        until process-group teardown and reject any attempt to reuse the runner.
        """
        self._failed = True

    def reset_dynamic_groups_state(self) -> None:
        if self._failed:
            raise RuntimeError(
                "DynamicShapeManager cannot be reused after schedule execution failed"
            )
        # Drain the previous iteration's broadcasts before dropping their buffers
        # and reissuing this iteration's: producer sends still in flight, plus any
        # consumer receives that no recv stage happened to consume via ensure_shape.
        for transfer in self._inflight:
            transfer.work.wait()
        for transfer in self._pending.values():
            transfer.work.wait()
        self._inflight = []
        self._pending = {}
        self.group_registered = dict.fromkeys(self._all_keys, False)
        self._registered_by.clear()
        for tensor_instances in self.dynamic_group_instances.values():
            for tensor in tensor_instances:
                tensor.reset_shape()
