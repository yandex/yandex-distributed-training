from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch.distributed.tensor import DTensor
from torch.profiler import record_function
from torch.utils._pytree import TreeSpec, tree_unflatten
from ya_fsdp import RaggedShardDTensor

from ydt_core.experimental.distributed.pipeline_parallel.common import SourceType
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.meta import (
    _MeshPlaceholder,
)
from ydt_core.experimental.distributed.pipeline_parallel.tensor_ops import (
    TensorOperations,
    TensorOperationsBuilder,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from torch.distributed.device_mesh import DeviceMesh

    from ydt_core.distributed.parallel_dims import ParallelDims
    from ydt_core.experimental.distributed.pipeline_parallel.meta_run.meta import (
        CPUObjectMeta,
        ModuleMeta,
        TensorMeta,
    )

    from .shape_manager import DynamicShapeManager

from abc import ABC, abstractmethod


def wait_event(
    stream: torch.cuda.Stream,
    event: torch.cuda.Event,
    wait_type: str,
    debug_mode: bool = False,
) -> None:
    if debug_mode:
        with torch.cuda.stream(stream):
            with record_function(wait_type):
                torch.zeros(1, device="cuda")
                stream.wait_event(event)
                torch.zeros(1, device="cuda")
    else:
        stream.wait_event(event)


TrackerKind = Literal["readiness", "usage"]
_CURRENT_SCHEDULE_INDEX: ContextVar[int | None] = ContextVar(
    "pp_schedule_index", default=None
)


@contextmanager
def track_schedule_index(schedule_index: int) -> Iterator[None]:
    token = _CURRENT_SCHEDULE_INDEX.set(schedule_index)
    try:
        yield
    finally:
        _CURRENT_SCHEDULE_INDEX.reset(token)


@dataclass(frozen=True, slots=True)
class StreamEventRecord:
    event: torch.cuda.Event
    generation: int


@dataclass(frozen=True, slots=True)
class StreamEventStats:
    recorded: int
    waits_enqueued: int
    same_stream_skipped: int
    already_observed_skipped: int
    source_records_replaced: int
    lifetime_resets: int


@dataclass(frozen=True, slots=True)
class WaitEdgeRecord:
    schedule_index: int | None
    reason: str
    source_stream: torch.cuda.Stream
    target_stream: torch.cuda.Stream
    generation: int
    owner_id: int | None


class StreamEventTracker:
    def __init__(
        self,
        *,
        kind: TrackerKind,
        debug_mode: bool = False,
        owner_id: int | None = None,
    ) -> None:
        self.kind = kind
        self.debug_mode = debug_mode
        self.owner_id = owner_id
        self._latest_by_source: dict[torch.cuda.Stream, StreamEventRecord] = {}
        self._observed_by_target: dict[
            torch.cuda.Stream, dict[torch.cuda.Stream, int]
        ] = {}
        self._next_generation = 1
        self._recorded = 0
        self._waits_enqueued = 0
        self._same_stream_skipped = 0
        self._already_observed_skipped = 0
        self._source_records_replaced = 0
        self._lifetime_resets = 0
        self._wait_edges: list[WaitEdgeRecord] = []

    def record(
        self,
        source_stream: torch.cuda.Stream,
        event: torch.cuda.Event | None = None,
    ) -> torch.cuda.Event:
        if event is None:
            event = source_stream.record_event()
        generation = self._next_generation
        self._next_generation += 1
        if source_stream in self._latest_by_source:
            self._source_records_replaced += 1
        self._latest_by_source[source_stream] = StreamEventRecord(event, generation)
        self._recorded += 1
        return event

    def wait_for_latest(
        self,
        target_stream: torch.cuda.Stream,
        *,
        wait_type: str,
    ) -> None:
        observed_by_source = self._observed_by_target.setdefault(target_stream, {})
        for source_stream, record in self._latest_by_source.items():
            if observed_by_source.get(source_stream, 0) >= record.generation:
                self._already_observed_skipped += 1
                continue
            if source_stream == target_stream:
                self._same_stream_skipped += 1
            else:
                wait_event(target_stream, record.event, wait_type, self.debug_mode)
                self._waits_enqueued += 1
                if self.debug_mode:
                    self._wait_edges.append(
                        WaitEdgeRecord(
                            schedule_index=_CURRENT_SCHEDULE_INDEX.get(),
                            reason=wait_type,
                            source_stream=source_stream,
                            target_stream=target_stream,
                            generation=record.generation,
                            owner_id=self.owner_id,
                        )
                    )
            observed_by_source[source_stream] = record.generation

    def start_new_lifetime(self) -> None:
        self._latest_by_source.clear()
        self._observed_by_target.clear()
        self._lifetime_resets += 1

    def snapshot_stats(self) -> StreamEventStats:
        return StreamEventStats(
            recorded=self._recorded,
            waits_enqueued=self._waits_enqueued,
            same_stream_skipped=self._same_stream_skipped,
            already_observed_skipped=self._already_observed_skipped,
            source_records_replaced=self._source_records_replaced,
            lifetime_resets=self._lifetime_resets,
        )

    def snapshot_wait_edges(self) -> tuple[WaitEdgeRecord, ...]:
        return tuple(self._wait_edges)


class StorageInstance:
    def __init__(
        self,
        storage_id: int,
        tensor_meta_ids: list[int],
        *,
        tensor_operations: TensorOperations | None = None,
    ) -> None:
        self.tensor_operations = (
            tensor_operations
            if tensor_operations is not None
            else TensorOperationsBuilder().build()
        )
        self.storage_id = storage_id
        self.storage: torch.UntypedStorage | None = None
        self.stream: torch.cuda.Stream | None = None
        self.tensor_instances: dict[int, TensorInstance] = {}
        self.usage_tracker = StreamEventTracker(kind="usage", owner_id=storage_id)
        self._received_storage_streams: dict[
            torch.UntypedStorage, torch.cuda.Stream
        ] = {}
        self.tensor_meta_ids = tensor_meta_ids
        self.device: torch.device | None = None
        self.dtype: torch.dtype | None = None
        self.numel: int | None = None
        self.debug_mode = False

    def register_tensor_storage(
        self, tensor_instance: TensorInstance, stream: torch.cuda.Stream
    ) -> None:
        assert tensor_instance.tensor is not None
        assert tensor_instance.id in self.tensor_meta_ids
        # assert self.storage is None or len(self.storing_log) > 0
        if self.storage is None:
            self.storage = self.tensor_operations.resolve(
                tensor_instance.tensor
            ).storage(tensor_instance.tensor)
            self.stream = stream
            self.device = tensor_instance.tensor.device
            self.dtype = tensor_instance.tensor.dtype
            self.numel = tensor_instance.tensor.numel()
        # if (
        #     self.dtype not in (torch.int64, torch.int32)
        #     and not tensor_instance.is_scalar()
        # ):
        #     if self.storage is not self.tensor_operations.resolve(tensor_instance.tensor).storage(tensor_instance.tensor):
        #         assert self.storage is get_storage(
        #             self.tensor_instances[tensor_instance.id].tensor
        #         )
        self.tensor_instances[tensor_instance.id] = tensor_instance
        self.debug_mode = tensor_instance.debug_mode

    def register_received_storage(
        self, tensor_instance: TensorInstance, stream: torch.cuda.Stream
    ) -> None:
        assert tensor_instance.tensor is not None
        assert self.tensor_instances.get(tensor_instance.id) is tensor_instance
        storage = self.tensor_operations.resolve(tensor_instance.tensor).storage(
            tensor_instance.tensor
        )
        self._received_storage_streams.setdefault(storage, stream)

    def refresh_fsdp_tensor_storage(
        self,
        tensor_instance: TensorInstance,
        tensor: torch.Tensor,
        storage: torch.UntypedStorage,
        stream: torch.cuda.Stream,
    ) -> None:
        if self.tensor_instances.get(tensor_instance.id) is not tensor_instance:
            raise RuntimeError(
                f"FSDP refresh cannot update unregistered TensorInstance "
                f"id={tensor_instance.id}"
            )
        self.storage = storage
        self.stream = stream
        self.device = tensor.device
        self.dtype = tensor.dtype
        self.numel = tensor.numel()

    def remove_tensor_instance(self, tensor_instance_id: int) -> None:
        if tensor_instance_id not in self.tensor_instances:
            return
        if self._received_storage_streams:
            tensor_instance = self.tensor_instances[tensor_instance_id]
            assert tensor_instance.tensor is not None
            storage = self.tensor_operations.resolve(tensor_instance.tensor).storage(
                tensor_instance.tensor
            )
            allocation_stream = self._received_storage_streams.get(storage)
            # Separate receives can materialize one metadata alias group as
            # independent allocations; only actual aliases keep this one alive.
            if allocation_stream is not None and not any(
                other.id != tensor_instance_id
                and other.tensor is not None
                and self.tensor_operations.resolve(other.tensor).storage(other.tensor)
                is storage
                for other in self.tensor_instances.values()
            ):
                self.usage_tracker.debug_mode = self.debug_mode
                self.usage_tracker.wait_for_latest(
                    allocation_stream, wait_type="wait_receive_allocation_release"
                )
                del self._received_storage_streams[storage]
        del self.tensor_instances[tensor_instance_id]
        if len(self.tensor_instances) == 0:
            self.wait_storage_events(self.debug_mode)
            self.storage = None
            self.stream = None
            self.usage_tracker.start_new_lifetime()

    def wait_storage_events(self, debug_mode: bool = False) -> None:
        if self.stream is None:
            return
        self.usage_tracker.debug_mode = debug_mode
        self.usage_tracker.wait_for_latest(self.stream, wait_type="wait_storage_events")

    def register_event(
        self, stream: torch.cuda.Stream, event: torch.cuda.Event | None = None
    ) -> torch.cuda.Event:
        return self.usage_tracker.record(stream, event)


class ObjectInstance(ABC):
    @abstractmethod
    def store(
        self,
        object: Any,
        stream: torch.cuda.Stream | None = None,
        *,
        validate_shape: bool = True,
    ) -> None:
        pass

    @abstractmethod
    def retrieve(self, stream: torch.cuda.Stream | None = None) -> Any:
        pass

    @abstractmethod
    def register_usage_event(
        self, stream: torch.cuda.Stream, event: torch.cuda.Event | None = None
    ) -> torch.cuda.Event | None:
        pass

    @abstractmethod
    def maybe_free_storage(self, drop: bool = False) -> None:
        pass


class TensorInstance(ObjectInstance):
    def __init__(
        self,
        tensor_meta: TensorMeta,
        storage_instance: StorageInstance,
    ) -> None:
        assert storage_instance.storage_id == tensor_meta.storage_id, (
            "Storage id does not match id from metadata"
        )

        self.tensor_meta = tensor_meta
        self.id = tensor_meta.id
        self.readiness_tracker = StreamEventTracker(
            kind="readiness", owner_id=tensor_meta.id
        )
        self.readiness_works: list[torch.distributed.Work] = []
        self.storage_instance = storage_instance
        self.tensor_operations = storage_instance.tensor_operations
        self.usage_count = 0
        self.is_empty = False
        self.tensor: torch.Tensor | None = None
        self.offset = 0
        self.grad: TensorInstance | None = None
        self.dynamic_shape_manager: DynamicShapeManager | None = None
        self.shape = torch.Size(tensor_meta.shape)
        self.shape_is_known = self.tensor_meta.dynamic_group_name is None
        self.is_input = tensor_meta.is_input
        self.debug_mode = False

    def is_dynamic_shape_tensor(self) -> bool:
        return self.tensor_meta.dynamic_group_name is not None

    def need_shape_inference(self) -> bool:
        return (
            self.tensor_meta.dynamic_group_name is not None and not self.shape_is_known
        )

    def set_shape(self, shape: torch.Size) -> None:
        self.shape = shape
        self.shape_is_known = True

    def reset_shape(self) -> None:
        self.shape_is_known = self.tensor_meta.dynamic_group_name is None

    @property
    def var_names(self) -> list[str]:
        return self.tensor_meta.var_names

    def register_readiness_event(
        self, stream: torch.cuda.Stream, event: torch.cuda.Event | None = None
    ) -> torch.cuda.Event | None:
        return self.readiness_tracker.record(stream, event)

    def _validate_shape(self, tensor: torch.Tensor, *, op_name: str) -> None:
        expected_shapes: tuple[torch.Size, ...]
        if self.tensor_meta.is_dtensor:
            expected_shapes = (self.tensor_meta.shape, self.tensor_meta.virtual_shape)
        else:
            expected_shapes = (self.tensor_meta.shape,)
        if self.tensor_meta.is_nested:
            if not tensor.is_nested:
                raise ValueError(
                    f"{op_name}: tensor nesting mismatch for TensorInstance id={self.id}. "
                    "Expected a nested tensor."
                )
            actual_shape = tensor.values().shape
        else:
            actual_shape = tensor.shape

        # Activation tensors may carry dynamic extents (e.g. offsets-like values).
        # Keep a softer invariant there: rank must match.
        if self.tensor_meta.source == SourceType.ACTIVATION:
            assert len(expected_shapes) == 1
            expected_shape = expected_shapes[0]
            if len(actual_shape) != len(expected_shape):
                raise ValueError(
                    f"{op_name}: activation rank mismatch for TensorInstance id={self.id}. "
                    f"Expected rank {len(expected_shape)} from shape {expected_shape}, "
                    f"got rank {len(actual_shape)} from shape {actual_shape}."
                )
            return

        if actual_shape not in expected_shapes:
            raise ValueError(
                f"{op_name}: tensor shape mismatch for TensorInstance id={self.id}. source ({self.tensor_meta.source})"
                f"Expected {expected_shapes}, got {actual_shape}."
            )

    def data_ptr(self) -> int:
        assert self.tensor is not None
        return self.tensor.data_ptr()

    def store(
        self,
        tensor: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
        detach: bool = True,
        *,
        validate_shape: bool = False,
    ) -> None:
        if stream is None:
            stream = torch.cuda.current_stream()
        if validate_shape:
            self._validate_shape(tensor, op_name="store")
        if self.tensor is not None and not self.is_empty and self.tensor is not tensor:
            self.override_store(tensor, stream=stream, detach=detach)
            return
        # if self.tensor is not None and self.tensor_meta.source == SourceType.ACTIVATION:
        #     raise ValueError(f"TensorInstance id={self.id} already has a tensor")
        if detach:
            self.tensor = tensor.detach().requires_grad_(tensor.requires_grad)
        else:
            self.tensor = tensor
        self.storage_instance.register_tensor_storage(self, stream)
        self.is_empty = False
        self.usage_count = 0

    def override_store(
        self,
        tensor: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
        detach: bool = True,
    ) -> None:
        if self.tensor is tensor:
            return
        if stream is None:
            stream = torch.cuda.current_stream()
        new_storage = self.tensor_operations.resolve(tensor).storage(tensor)
        old_storage = (
            self.tensor_operations.resolve(self.tensor).storage(self.tensor)
            if self.tensor is not None
            else None
        )
        if old_storage is not None and new_storage is old_storage:
            self.readiness_tracker.start_new_lifetime()
            self.tensor = (
                tensor.detach().requires_grad_(tensor.requires_grad)
                if detach
                else tensor
            )
            self.storage_instance.register_tensor_storage(self, stream)
            self.is_empty = False
            self.usage_count = 0
            return
        surviving_aliases = set(self.storage_instance.tensor_instances) - {self.id}
        if surviving_aliases:
            raise RuntimeError(
                f"Cannot rebind TensorInstance id={self.id} to a different allocation "
                f"while aliases {sorted(surviving_aliases)} remain live"
            )
        self.storage_instance.usage_tracker.wait_for_latest(
            stream, wait_type="wait_storage_rebind"
        )
        self.free_storage(drop=True)
        self.store(tensor, stream, detach=detach)

    def refresh_fsdp_binding(
        self,
        tensor: torch.Tensor,
        storage: torch.UntypedStorage,
        *,
        stream: torch.cuda.Stream,
        event: torch.cuda.Event,
    ) -> None:
        if self.tensor_meta.source != SourceType.PARAM:
            raise TypeError(
                f"FSDP binding refresh requires a PARAM TensorInstance, got "
                f"{self.tensor_meta.source} for id={self.id}"
            )
        if self.tensor is tensor:
            raise RuntimeError(
                f"FSDP binding refresh received unchanged TensorInstance id={self.id}"
            )
        self.tensor = tensor
        self.storage_instance.refresh_fsdp_tensor_storage(self, tensor, storage, stream)
        self.is_empty = False
        self.readiness_tracker.start_new_lifetime()
        self.register_readiness_event(stream, event)

    def accumulate_tensor(
        self,
        tensor: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
        *,
        validate_shape: bool = False,
    ) -> None:
        def get_mesh(tensor: torch.Tensor) -> DeviceMesh | None:
            if isinstance(tensor, (DTensor, RaggedShardDTensor)):
                return tensor.device_mesh
            return None

        if stream is None:
            stream = torch.cuda.current_stream()
        if self.tensor is None:
            # if (
            #     not isinstance(tensor, (DTensor, RaggedShardDTensor))
            #     and tensor.is_floating_point()
            #     and tensor.dtype == torch.bfloat16
            # ):
            #     tensor = tensor.float()
            self.store(tensor, stream)
        elif get_mesh(self.tensor) != get_mesh(tensor):
            self.override_store(tensor, stream)
        else:
            if validate_shape:
                self._validate_shape(tensor, op_name="accumulate_tensor")
            req_grad = self.tensor.requires_grad
            self.tensor.requires_grad_(False)
            with stream:
                for work in self.readiness_works:
                    work.wait()
                self.readiness_works = []
            with torch.no_grad():
                self.tensor += tensor
            self.tensor = self.tensor.requires_grad_(req_grad)
            event = stream.record_event()
            self.readiness_tracker.record(stream, event)
            self.storage_instance.register_event(stream, event)

    def zero_grad(self) -> None:
        assert self.tensor is not None
        if self.tensor.grad is not None:
            self.tensor.grad = None
        if self.grad is not None:
            self.grad.maybe_free_storage(drop=True)

    def set_grads(self, stream: torch.cuda.Stream | None = None) -> None:
        assert self.tensor is not None
        if self.grad is not None:
            raw_gradient = self.grad.retrieve(stream=stream, detach=False)
            if self.tensor.grad is None:
                self.tensor.grad = raw_gradient

    def set_grads_as_attr(self, attr_name: str) -> None:
        assert self.tensor is not None
        if self.grad is not None and self.tensor.grad is None:
            self.tensor.__setattr__(attr_name, self.grad.retrieve(detach=False))

    def register_readiness_work(self, work: torch.distributed.Work | None) -> None:
        if work is None:
            return
        self.readiness_works.append(work)

    def is_scalar(self) -> bool:
        return (
            len(self.tensor_meta.consumer_stages) == 0
            and len(self.tensor_meta.shape) == 0
        )

    def detach_allowed(self) -> bool:
        return self.tensor is not None and not self.tensor_meta.is_input

    def register_usage_event(
        self, stream: torch.cuda.Stream, event: torch.cuda.Event | None = None
    ) -> torch.cuda.Event | None:
        if event is None:
            event = stream.record_event()
        self.usage_count += 1
        return self.storage_instance.register_event(stream, event)

    def retrieve(
        self, stream: torch.cuda.Stream | None = None, detach: bool = True
    ) -> torch.Tensor | None:
        if stream is None:
            stream = torch.cuda.current_stream()
        self.readiness_tracker.debug_mode = self.debug_mode
        self.readiness_tracker.wait_for_latest(stream, wait_type="wait_retrieve_event")
        with stream:
            for work in self.readiness_works:
                work.wait()
            self.readiness_works = []
        if (
            detach and self.tensor is not None and self.detach_allowed()
        ):  # self.tensor is not None and not self.tensor_meta.is_input:
            return self.tensor.detach().requires_grad_(self.tensor.requires_grad)
        else:
            return self.tensor

    def require_tensor(
        self, stream: torch.cuda.Stream | None = None, *, detach: bool = True
    ) -> torch.Tensor:
        tensor = self.retrieve(stream=stream, detach=detach)
        if tensor is None:
            raise RuntimeError(f"TensorInstance id={self.id} has no live tensor")
        return tensor

    def wait_usage_events(self, stream: torch.cuda.Stream) -> None:
        self.storage_instance.usage_tracker.debug_mode = self.debug_mode
        self.storage_instance.usage_tracker.wait_for_latest(
            stream, wait_type="wait_usage_event"
        )

    def drop_data(self) -> None:
        if self.tensor_meta.is_input:
            return
        if self.tensor is not None:
            if self.tensor.is_cuda:
                stream = torch.cuda.current_stream(self.tensor.device)
                self.retrieve(stream=stream, detach=False)
                self.wait_usage_events(stream)
            ops = self.tensor_operations.resolve(self.tensor)
            ops.storage(self.tensor)
            self.storage_instance.remove_tensor_instance(self.id)
            ops.drop(self.tensor)
            self.is_empty = True
            self.readiness_tracker.start_new_lifetime()

    @property
    def dtype(self) -> torch.dtype:
        return self.tensor_meta.dtype

    @property
    def device(self) -> torch.device:
        return self.tensor_meta.device

    def free_storage(self, drop: bool = False) -> None:
        if drop:
            if self.tensor_meta.is_input or self.tensor_meta.source == SourceType.PARAM:
                self.storage_instance.remove_tensor_instance(self.id)
            else:
                self.drop_data()
            self.tensor = None
            self.readiness_tracker.start_new_lifetime()
        else:
            self.drop_data()

    def maybe_free_storage(self, drop: bool = False) -> None:
        """Usage aware free storage.

        Free the storage if the tensor is not used anymore by any consumer stage.
        """
        if self.tensor_meta.source == SourceType.PARAM:
            raise ValueError("Cannot free storage of param tensor")
        # TODO: handle consumer stages verification wrt pp partitioning
        if not self.is_scalar():
            if (
                self.usage_count >= len(self.tensor_meta.consumer_stages)
                or self.is_empty
            ):
                self.usage_count = 0
                self.free_storage(drop=drop)


class CPUObjectInstance(ObjectInstance):
    def __init__(
        self, cpu_object_meta: CPUObjectMeta, parallel_dims: ParallelDims | None
    ) -> None:
        self.cpu_object_meta = cpu_object_meta

        self.args = cpu_object_meta.args or []
        self.kwargs = cpu_object_meta.kwargs or {}
        self.object = cpu_object_meta.object
        self.cls = cpu_object_meta.cls
        self.is_input = cpu_object_meta.is_input
        self._init_meshes(parallel_dims)
        self._init_object()

    @property
    def var_names(self) -> list[str]:
        return self.cpu_object_meta.var_names

    def _init_meshes(self, parallel_dims: ParallelDims | None) -> None:
        if parallel_dims is None:
            return
        for i in range(len(self.args)):
            if isinstance(self.args[i], _MeshPlaceholder):
                self.args[i] = parallel_dims.meshes[self.args[i].mesh_dim_name]
        for key in self.kwargs.keys():
            if isinstance(self.kwargs[key], _MeshPlaceholder):
                self.kwargs[key] = parallel_dims.meshes[self.kwargs[key].mesh_dim_name]
        if isinstance(self.cpu_object_meta.object, _MeshPlaceholder):
            assert self.cpu_object_meta.object.mesh_dim_name is not None
            self.object = parallel_dims.meshes[
                self.cpu_object_meta.object.mesh_dim_name
            ]

    def _init_object(self) -> None:
        if self.args or self.kwargs:
            if self.cls is None:
                raise ValueError("CPU object constructor arguments require a class")
            self.object = self.cls(*self.args, **self.kwargs)

    def store(
        self,
        cpu_object: Any,
        stream: torch.cuda.Stream | None = None,
        *,
        validate_shape: bool = True,
    ) -> None:
        meta_obj = self.cpu_object_meta.object
        if (
            cpu_object is not None
            and meta_obj is not None
            and type(cpu_object) is not type(meta_obj)
        ):
            raise ValueError(
                f"CPU object type mismatch for CPUObjectInstance id={self.cpu_object_meta.id}. Expected {type(meta_obj)}, got {type(cpu_object)}."
            )
        self.object = cpu_object

    def retrieve(self, stream: torch.cuda.Stream | None = None) -> Any:
        object = self.object
        if isinstance(object, torch.distributed.Work):
            self.object = None
        return object

    def register_usage_event(
        self, stream: torch.cuda.Stream, event: torch.cuda.Event | None = None
    ) -> torch.cuda.Event | None:
        pass

    def maybe_free_storage(self, drop: bool = False) -> None:
        pass

    def register_readiness_event(
        self, stream: torch.cuda.Stream, event: torch.cuda.Event | None = None
    ) -> torch.cuda.Event | None:
        pass


@dataclass(frozen=True, slots=True)
class ResolvedFSDPBinding:
    parameter_id: int
    tensor_instance: TensorInstance
    parameter: torch.Tensor
    storage: torch.UntypedStorage


class ModuleInstance(ObjectInstance):
    def __init__(
        self, module_meta: ModuleMeta, param_instances: list[TensorInstance]
    ) -> None:
        self.module_meta = module_meta
        self.param_instances = param_instances
        self.module: torch.nn.Module | None = None
        self._parameter_names_by_id: dict[int, str] | None = None

    def store(
        self,
        module: torch.nn.Module,
        stream: torch.cuda.Stream | None = None,
        *,
        validate_shape: bool = True,
    ) -> None:
        if stream is None:
            stream = torch.cuda.current_stream()
        self.module = module
        if not self.param_instances:
            return
        named_params = list(self.module.named_parameters())
        if len(self.param_instances) != len(named_params):
            raise ValueError(
                f"Module {self.module_meta.id!r} has {len(named_params)} runtime "
                f"parameters but {len(self.param_instances)} metadata parameters"
            )
        parameter_names_by_id = {
            param_instance.id: name
            for param_instance, (name, _) in zip(
                self.param_instances, named_params, strict=True
            )
        }
        if len(parameter_names_by_id) != len(self.param_instances):
            raise ValueError(
                f"Module {self.module_meta.id!r} has duplicate parameter metadata IDs"
            )
        if self._parameter_names_by_id is None:
            self._parameter_names_by_id = parameter_names_by_id
        elif self._parameter_names_by_id != parameter_names_by_id:
            raise RuntimeError(
                f"Parameter slots changed for module {self.module_meta.id!r}"
            )
        for param_instance, (_, param) in zip(
            self.param_instances, named_params, strict=True
        ):
            if param_instance.tensor is None:
                param_instance.store(param, stream=stream, detach=False)
            else:
                param_instance.override_store(param, stream=stream, detach=False)
            event = stream.record_event()
            param_instance.register_usage_event(stream, event)
            param_instance.register_readiness_event(stream, event)
            if param_instance.grad is not None and param.grad is not None:
                param_instance.grad.override_store(
                    param.grad, stream=stream, detach=False
                )
                param_instance.grad.register_usage_event(stream, event)
                param_instance.grad.register_readiness_event(stream, event)

    def fsdp_parameter_ids(self) -> tuple[int, ...]:
        if self._parameter_names_by_id is None:
            raise RuntimeError(
                f"Module {self.module_meta.id!r} is not linked to runtime parameters"
            )
        return tuple(self._parameter_names_by_id)

    def resolve_fsdp_bindings(
        self, parameter_ids: tuple[int, ...]
    ) -> tuple[ResolvedFSDPBinding, ...]:
        if self._parameter_names_by_id is None or self.module is None:
            raise RuntimeError(
                f"Module {self.module_meta.id!r} is not linked to runtime parameters"
            )
        instances_by_id = {
            param_instance.id: param_instance for param_instance in self.param_instances
        }
        resolved = []
        for parameter_id in parameter_ids:
            name = self._parameter_names_by_id.get(parameter_id)
            if name is None:
                raise KeyError(
                    f"Module {self.module_meta.id!r} does not own FSDP parameter "
                    f"ID {parameter_id}"
                )
            parameter = self.module.get_parameter(name)
            if not isinstance(parameter, torch.Tensor):
                raise TypeError(
                    f"Module {self.module_meta.id!r} parameter {name!r} contains "
                    f"{type(parameter).__name__}, expected Tensor"
                )
            tensor_instance = instances_by_id[parameter_id]
            if tensor_instance.tensor_meta.source != SourceType.PARAM:
                raise TypeError(
                    f"FSDP parameter ID {parameter_id} is not a PARAM TensorInstance"
                )
            if (
                tensor_instance.storage_instance.tensor_instances.get(parameter_id)
                is not tensor_instance
            ):
                raise RuntimeError(
                    f"FSDP parameter ID {parameter_id} is not registered with its "
                    "StorageInstance"
                )
            resolved.append(
                ResolvedFSDPBinding(
                    parameter_id=parameter_id,
                    tensor_instance=tensor_instance,
                    parameter=parameter,
                    storage=tensor_instance.tensor_operations.resolve(
                        parameter
                    ).storage(parameter),
                )
            )
        return tuple(resolved)

    def refresh_fsdp_bindings(
        self,
        bindings: tuple[ResolvedFSDPBinding, ...],
        *,
        stream: torch.cuda.Stream,
        event: torch.cuda.Event,
    ) -> None:
        for binding in bindings:
            binding.tensor_instance.refresh_fsdp_binding(
                binding.parameter,
                binding.storage,
                stream=stream,
                event=event,
            )

    def retrieve(self, stream: torch.cuda.Stream | None = None) -> torch.nn.Module:
        if self.module is None:
            raise RuntimeError(f"Module {self.module_meta.id!r} is not linked")
        return self.module

    @property
    def var_names(self) -> list[str]:
        return self.module_meta.var_names

    def register_usage_event(
        self, stream: torch.cuda.Stream, event: torch.cuda.Event | None = None
    ) -> None:
        if event is None:
            event = stream.record_event()
        for param_instance in self.param_instances:
            param_instance.register_usage_event(stream, event)

    def maybe_free_storage(self, drop: bool = False) -> None:
        return None

    def register_readiness_event(
        self, stream: torch.cuda.Stream, event: torch.cuda.Event | None = None
    ) -> None:
        if event is None:
            event = stream.record_event()
        for param_instance in self.param_instances:
            param_instance.register_readiness_event(stream, event)


type InstanceList = list[TensorInstance | ModuleInstance | CPUObjectInstance]
type InstanceDict = dict[str, TensorInstance | ModuleInstance | CPUObjectInstance]


class CollectionInstance:
    """Runtime mirror of :class:`CollectionMeta`: leaf Instances + pytree spec.

    ``leaves`` are the per-leaf Instances (``TensorInstance`` /
    ``CPUObjectInstance`` / ``ModuleInstance``) in pytree leaf order; ``spec`` is
    the ``TreeSpec``. :meth:`retrieve` pulls each leaf's real runtime value and
    rebuilds the original nested structure via ``tree_unflatten``.
    """

    def __init__(self, leaves: InstanceList, spec: TreeSpec) -> None:
        self.leaves = leaves
        self.spec = spec

    def retrieve(self, stream: torch.cuda.Stream | None = None) -> Any:
        return tree_unflatten(
            [leaf.retrieve(stream=stream) for leaf in self.leaves], self.spec
        )


def extract_from_instance_collection(collection: Any, stream: torch.cuda.Stream) -> Any:
    if isinstance(collection, TensorInstance):
        return collection.retrieve(stream=stream)
    elif isinstance(collection, ModuleInstance):
        return collection.retrieve(stream=stream)
    elif isinstance(collection, CPUObjectInstance):
        return collection.retrieve(stream=stream)
    elif isinstance(collection, (list, tuple)):
        return type(collection)(
            extract_from_instance_collection(item, stream=stream) for item in collection
        )
    elif isinstance(collection, dict):
        return {
            k: extract_from_instance_collection(v, stream=stream)
            for k, v in collection.items()
        }
    return collection
