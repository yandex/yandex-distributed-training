from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.distributed as dist
from torch._tensor import Tensor
from torch.distributed.device_mesh import DeviceMesh
from torch.profiler import record_function
from ya_fsdp import RaggedShardDTensor

from ydt_core.distributed.clip_grad import clip_grad_norm_
from ydt_core.distributed.yccl.p2p import YcclRecv, YcclSend
from ydt_core.experimental.distributed.pipeline_parallel.common import (
    GATED_DELTA_NET_2_TAG,
    GATED_DELTA_NET_TAG,
    VISION_EMBEDDING_TAG,
    VLM_INJECT_VISION_EMBEDDINGS_TAG,
    SourceType,
    StageType,
)
from ydt_core.experimental.distributed.pipeline_parallel.dx_linear import ModuleDX
from ydt_core.experimental.distributed.pipeline_parallel.fsdp import (
    FSDPBindingTransition,
    FSDPGradientInput,
    PPFSDPOpProvider,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.meta import StageMeta
from ydt_core.experimental.distributed.pipeline_parallel.schedule_runner.stream_manager import (
    resolve_streams,
    stage_streams,
)
from ydt_core.experimental.distributed.pipeline_parallel.tensor_ops import (
    TensorOperations,
    TensorOperationsBuilder,
)
from ydt_core.experimental.distributed.pipeline_parallel.utils import (
    flatten_pytree_leaves,
)

from .context import AutogradGraphContext, StageContext, _FSDPBindingSlot
from .instance import (
    CollectionInstance,
    CPUObjectInstance,
    InstanceList,
    ModuleInstance,
    ResolvedFSDPBinding,
    TensorInstance,
)

if TYPE_CHECKING:
    from ydt_core.lr_scheduler import LambdaLRGroup

type TensorsBySource = dict[SourceType, Sequence[torch.Tensor]]
type StageValuesBySource = dict[SourceType, Sequence[Any]]
type StageInstancesBySource = dict[SourceType, InstanceList]
type TensorsWorksBySource = dict[
    SourceType, list[tuple[torch.Tensor, torch.distributed.Work | None]]
]
type TensorInstancesBySource = dict[SourceType, list[TensorInstance]]


def _record_stage(stage_repr: Callable[[], str]) -> AbstractContextManager[None]:
    if not torch._C._autograd._profiler_enabled():
        return nullcontext()
    return record_function(stage_repr())


class StageOptimizer:
    debug_mode = False
    enable_auto_free = False

    def __init__(
        self,
        input_dict: TensorInstancesBySource,
        streams: Sequence[torch.cuda.Stream],
        pp_mesh: DeviceMesh | None = None,
    ) -> None:
        self.input_dict = input_dict
        self.streams = resolve_streams(streams=streams)
        self.stream = self.streams[0]
        self.pp_mesh = pp_mesh
        self.optimizers: tuple[torch.optim.Optimizer, ...] = ()
        self.optimizer_context: Callable[[], AbstractContextManager[Any]] = nullcontext
        self.grad_norm: torch.Tensor | None = None

    def stage_repr(self) -> str:
        return "Optimizer step"

    def bind(
        self,
        *,
        optimizers: Sequence[torch.optim.Optimizer],
        lr_scheduler: "LambdaLRGroup",
        max_grad_norm: float,
        wait_for_checkpoint_staging: Callable[[], None],
        optimizer_context: Callable[[], AbstractContextManager[Any]] | None = None,
    ) -> None:
        if self.optimizers:
            raise RuntimeError("PP optimizer stage is already bound")
        optimizer_tuple = tuple(optimizers)
        parameters = [
            parameter
            for optimizer in optimizer_tuple
            for group in optimizer.param_groups
            for parameter in group["params"]
        ]
        if not parameters:
            raise ValueError(
                "PP optimizer stage requires at least one optimizer parameter"
            )
        parameter_ids = {id(parameter) for parameter in parameters}
        if len(parameter_ids) != len(parameters):
            raise ValueError(
                "PP optimizer stage requires every parameter to belong to exactly "
                "one optimizer parameter group"
            )
        instances = self.input_dict[SourceType.PARAM]
        instances = list(
            dict.fromkeys(
                instance
                for instance in instances
                if id(instance.tensor) in parameter_ids
            )
        )
        by_parameter = {id(instance.tensor): instance for instance in instances}
        if len(by_parameter) != len(instances) or by_parameter.keys() != parameter_ids:
            raise ValueError(
                "PP optimizer parameters must map to exactly one local TensorInstance each"
            )
        parameter_instances = [by_parameter[id(parameter)] for parameter in parameters]
        self.input_dict = {
            SourceType.PARAM: parameter_instances,
            SourceType.GRAD: [
                instance.grad
                for instance in parameter_instances
                if instance.grad is not None
            ],
        }
        self._parameters = tuple(parameters)
        self.lr_scheduler = lr_scheduler
        self.max_grad_norm = max_grad_norm
        self.wait_for_checkpoint_staging = wait_for_checkpoint_staging
        self.optimizer_context = optimizer_context or nullcontext
        self.optimizers = optimizer_tuple

    def retrieve_inputs(self) -> dict[SourceType, list[torch.Tensor | None]]:
        return {
            source: [
                instance.retrieve(stream=self.stream, detach=False)
                for instance in instances
            ]
            for source, instances in self.input_dict.items()
        }

    @torch.no_grad()
    def run(self) -> None:
        if not self.optimizers:
            raise RuntimeError("PP optimizer stage is not bound")
        with (
            torch.cuda.stream(self.stream),
            self.optimizer_context(),
            _record_stage(self.stage_repr),
        ):
            try:
                if self.debug_mode:
                    torch.zeros(1, device=self.stream.device)
                self.retrieve_inputs()
                for instance in self.input_dict[SourceType.PARAM]:
                    instance.wait_usage_events(self.stream)
                    instance.set_grads(stream=self.stream)
                self.grad_norm = clip_grad_norm_(
                    self._parameters,
                    self.max_grad_norm,
                    pp_mesh=self.pp_mesh,
                )
                self.wait_for_checkpoint_staging()
                for optimizer in self.optimizers:
                    optimizer.step()
                for optimizer in self.optimizers:
                    optimizer.zero_grad(set_to_none=True)
                event = self.stream.record_event()
                for gradient in self.input_dict[SourceType.GRAD]:
                    if gradient.tensor is not None:
                        gradient.register_usage_event(self.stream, event)
                        gradient.free_storage(drop=True)
                self.lr_scheduler.step()
                for instance in self.input_dict[SourceType.PARAM]:
                    instance.register_readiness_event(self.stream, event)
                if self.debug_mode:
                    torch.zeros(1, device=self.stream.device)
            finally:
                # zero_grad may release allocations owned by communication streams.
                for stream in self.streams[1:]:
                    stream.wait_stream(self.stream)


class FSDPBindings:
    def __init__(
        self,
        provider: PPFSDPOpProvider,
        module_instances: list[ModuleInstance],
    ) -> None:
        self.provider = provider
        self.module_instances = module_instances
        self._slots: tuple[_FSDPBindingSlot, ...] | None = None

    def initialize(self) -> None:
        parameter_ids = self.provider.parameter_ids
        if len(parameter_ids) != len(set(parameter_ids)):
            raise ValueError("FSDP provider parameter IDs must be unique")
        owners: dict[int, ModuleInstance] = {}
        expected_ids = set(parameter_ids)
        for module_instance in self.module_instances:
            owned_expected_ids = expected_ids.intersection(
                param_instance.id for param_instance in module_instance.param_instances
            )
            if not owned_expected_ids:
                continue
            runtime_ids = set(module_instance.fsdp_parameter_ids())
            if not owned_expected_ids.issubset(runtime_ids):
                missing = sorted(owned_expected_ids - runtime_ids)
                raise ValueError(
                    f"Module {module_instance.module_meta.id!r} is missing runtime "
                    f"parameter bindings for IDs {missing}"
                )
            for parameter_id in owned_expected_ids:
                if parameter_id in owners:
                    raise ValueError(
                        f"FSDP parameter ID {parameter_id} is present in multiple "
                        "module instances"
                    )
                owners[parameter_id] = module_instance
        if set(owners) != expected_ids:
            missing = sorted(expected_ids - set(owners))
            raise ValueError(
                f"Missing FSDP runtime bindings for parameter IDs {missing}"
            )
        self._slots = tuple(
            _FSDPBindingSlot(parameter_id, owners[parameter_id])
            for parameter_id in parameter_ids
        )
        for _, binding in self._resolve_all():
            if binding.tensor_instance.tensor is not binding.parameter:
                raise RuntimeError(
                    f"Initial FSDP runtime binding for parameter ID "
                    f"{binding.parameter_id} is stale"
                )

    def _require_slots(self) -> tuple[_FSDPBindingSlot, ...]:
        if self._slots is None:
            raise RuntimeError("FSDP bindings were not initialized")
        return self._slots

    def _resolve_all(
        self,
    ) -> tuple[tuple[ModuleInstance, ResolvedFSDPBinding], ...]:
        return tuple(
            (
                slot.module_instance,
                slot.module_instance.resolve_fsdp_bindings((slot.parameter_id,))[0],
            )
            for slot in self._require_slots()
        )

    def collect_accumulated_gradients(
        self, stream: torch.cuda.Stream
    ) -> tuple[FSDPGradientInput, ...]:
        gradients = []
        for _, binding in self._resolve_all():
            grad_instance = binding.tensor_instance.grad
            gradients.append(
                FSDPGradientInput(
                    parameter_id=binding.parameter_id,
                    gradient=(
                        grad_instance.retrieve(stream=stream, detach=False)
                        if grad_instance is not None
                        else None
                    ),
                )
            )
        return tuple(gradients)

    def release_accumulated_gradients(self, stream: torch.cuda.Stream) -> None:
        released: set[int] = set()
        event = None
        for _, binding in self._resolve_all():
            grad_instance = binding.tensor_instance.grad
            if (
                grad_instance is not None
                and grad_instance.tensor is not None
                and id(grad_instance) not in released
            ):
                if event is None:
                    event = stream.record_event()
                grad_instance.register_usage_event(stream=stream, event=event)
                grad_instance.free_storage(drop=True)
                released.add(id(grad_instance))

    def register_readiness_event(self, stream: torch.cuda.Stream) -> None:
        event = stream.record_event()
        for _, binding in self._resolve_all():
            binding.tensor_instance.register_readiness_event(stream, event)

    def refresh(
        self,
        *,
        stream: torch.cuda.Stream,
        event: torch.cuda.Event,
    ) -> None:
        resolved = self._resolve_all()
        changed = tuple(
            (module_instance, binding)
            for module_instance, binding in resolved
            if binding.tensor_instance.tensor is not binding.parameter
        )
        if not changed:
            raise RuntimeError(
                "FSDP provider reported a parameter transition, but no runtime "
                "binding changed"
            )
        by_module: dict[ModuleInstance, list[ResolvedFSDPBinding]] = defaultdict(list)
        for module_instance, binding in changed:
            by_module[module_instance].append(binding)
        for module_instance, bindings in by_module.items():
            module_instance.refresh_fsdp_bindings(
                tuple(bindings), stream=stream, event=event
            )


class _ModelStageInstanceBase(ABC):
    debug_mode = False

    def __init__(
        self,
        stage_meta: StageMeta,
        module_id: str,
        micro_batch_idx: int,
        input_dict: StageInstancesBySource | None,
        output_dict: StageInstancesBySource | None,
        args_instances: CollectionInstance,
        kwargs_instances: CollectionInstance,
        fn: Callable[..., Any] | None = None,
        stream: torch.cuda.Stream | tuple[torch.cuda.Stream, ...] | None = None,
        streams: tuple[torch.cuda.Stream, ...] | list[torch.cuda.Stream] | None = None,
        tensor_operations: TensorOperations | None = None,
    ) -> None:
        self.tensor_operations = (
            tensor_operations
            if tensor_operations is not None
            else TensorOperationsBuilder().build()
        )
        self.stage_meta = stage_meta
        self.module_id = module_id
        self.input_dict = input_dict or {}
        self.output_dict = output_dict or {}
        self.micro_batch_idx = micro_batch_idx
        self.initialized = False
        self.is_leaf_stage = False
        self.enable_auto_free = True
        self.args_instances = args_instances
        self.kwargs_instances = kwargs_instances
        self.fn = fn
        self.streams = resolve_streams(stream, streams)
        self.stream = self.streams[0]
        self.stage_requires_grad = self.stage_meta.stage_requires_grad

    def retrieve(self) -> tuple[StageValuesBySource, Any, Any]:
        input_dict = self.retrieve_inputs()
        args = self.args_instances.retrieve(stream=self.stream)
        kwargs = self.kwargs_instances.retrieve(stream=self.stream)
        return input_dict, args, kwargs

    def retrieve_inputs(self) -> StageValuesBySource:
        input_dict: StageValuesBySource = {
            source: [
                tensor_instance.retrieve(stream=self.stream)
                for tensor_instance in tensor_instances
            ]
            for source, tensor_instances in self.input_dict.items()
        }
        return input_dict

    def mark_inputs_used(self) -> None:
        event = self.stream.record_event()
        for inputs in self.input_dict.values():
            for input in inputs:
                input.register_usage_event(stream=self.stream, event=event)

    def maybe_free_inputs(self) -> None:
        if not self.is_leaf_stage:
            for source, inputs in self.input_dict.items():
                if source != SourceType.PARAM:
                    for input in inputs:
                        input.maybe_free_storage(drop=True)

    @abstractmethod
    def _store_tensor(
        self,
        output_instance: TensorInstance | CPUObjectInstance | ModuleInstance,
        tensor: Any,
    ) -> None:
        raise NotImplementedError

    def register_outputs(
        self,
        outputs: StageValuesBySource,
        *,
        skip_output_ids: frozenset[int] = frozenset(),
    ) -> None:
        event = self.stream.record_event()
        for source, output_tensors in outputs.items():
            output_instances = self.output_dict[source]
            for (
                output_tensor,
                output_instance,
            ) in zip(output_tensors, output_instances, strict=True):
                if (
                    source == SourceType.FWD_OUTPUT
                    and isinstance(output_instance, TensorInstance)
                    and output_instance.id in skip_output_ids
                    and (output_instance.tensor is None or output_instance.is_empty)
                ):
                    continue
                self._store_tensor(output_instance, output_tensor)
                output_instance.register_readiness_event(
                    stream=self.stream, event=event
                )

    @abstractmethod
    def _run(
        self,
        ctx: StageContext,
        input_dict: StageValuesBySource,
        *args: Any,
        **kwargs: Any,
    ) -> StageValuesBySource:
        raise NotImplementedError

    def validate_ctx(self, ctx: StageContext) -> None:
        """Stage-local context validation hook."""
        return

    def _fail_missing_ctx_attrs(self, ctx: StageContext, attrs: list[str]) -> None:
        raise RuntimeError(
            f"{type(self).__name__} missing ctx attrs: {', '.join(attrs)} "
            f"(module_id={ctx.stage_id}, micro_batch_idx={ctx.micro_batch_idx})."
        )

    def wait_works(self, ctx: StageContext) -> None:
        for work in ctx.works:
            work.wait()
        ctx.works = []

    @abstractmethod
    def stage_repr(self) -> str:
        raise NotImplementedError

    def run(
        self, ctx: StageContext, *, skip_output_ids: frozenset[int] = frozenset()
    ) -> StageValuesBySource:
        self.validate_ctx(ctx)
        with stage_streams(self.streams):
            with _record_stage(self.stage_repr):
                if self.debug_mode:
                    torch.zeros(1, device=self.stream.device)
                input_dict, args, kwargs = self.retrieve()
                self.wait_works(ctx)
                outputs = self._run(ctx, input_dict, *args, **kwargs)
                self.mark_inputs_used()
                self.register_outputs(outputs, skip_output_ids=skip_output_ids)
                if self.enable_auto_free:
                    self.maybe_free_inputs()
                if self.debug_mode:
                    torch.zeros(1, device=self.stream.device)
        return outputs


class _FSDPStageInstanceBase(ABC):
    """Base class for FSDP stages: UNSHARD, RESHARD, REDUCE."""

    debug_mode = False

    def __init__(
        self,
        module_id: str,
        micro_batch_idx: int,
        input_dict: TensorInstancesBySource | None,
        output_dict: TensorInstancesBySource | None,
        module_instances: list[ModuleInstance],
        stream: torch.cuda.Stream | tuple[torch.cuda.Stream, ...] | None = None,
        streams: tuple[torch.cuda.Stream, ...] | list[torch.cuda.Stream] | None = None,
        *,
        fsdp_provider: PPFSDPOpProvider | None = None,
        fsdp_bindings: FSDPBindings | None = None,
    ) -> None:
        self.module_id = module_id
        self.micro_batch_idx = micro_batch_idx
        self.input_dict = input_dict or {}
        self.output_dict = output_dict or {}
        self.streams = resolve_streams(stream, streams)
        self.stream = self.streams[0]
        self.enable_auto_free = True
        self.fsdp_provider = fsdp_provider
        self.module_instances = module_instances
        self.fsdp_bindings = fsdp_bindings

    def retrieve_inputs(self) -> dict[SourceType, list[torch.Tensor | None]]:
        return {
            source: [
                ti.retrieve(stream=self.stream, detach=False) for ti in tensor_instances
            ]
            for source, tensor_instances in self.input_dict.items()
        }

    def refresh_fsdp_bindings(self, transition: FSDPBindingTransition) -> None:
        if transition.gradients_rebound:
            raise RuntimeError(
                "PP FSDP providers must publish accumulated gradients through "
                "provider-owned slots, not module-visible gradient rebinding"
            )
        if not transition.parameters_changed:
            return
        if self.fsdp_bindings is None:
            raise RuntimeError("FSDP parameter transition has no runtime binding map")
        event = self.stream.record_event()
        self.fsdp_bindings.refresh(stream=self.stream, event=event)

    @abstractmethod
    def _run(self) -> dict[SourceType, list[torch.Tensor | None]] | None:
        raise NotImplementedError

    @abstractmethod
    def stage_repr(self) -> str:
        raise NotImplementedError

    def run(self) -> None:
        with stage_streams(self.streams):
            with _record_stage(self.stage_repr):
                if self.debug_mode:
                    torch.zeros(1, device=self.stream.device)
                self._run()
                if self.debug_mode:
                    torch.zeros(1, device=self.stream.device)


class _P2PStageInstanceBase(ABC):
    """Base class for P2P stages: SEND, RECV, SEND_RECV."""

    debug_mode = False

    def __init__(
        self,
        module_id: str,
        micro_batch_idx: int,
        input_dict: TensorInstancesBySource | None,
        output_dict: TensorInstancesBySource | None,
        fn: Callable[..., Any] | None = None,
        stream: torch.cuda.Stream | tuple[torch.cuda.Stream, ...] | None = None,
        streams: tuple[torch.cuda.Stream, ...] | list[torch.cuda.Stream] | None = None,
        *,
        peer_rank: int = 0,
        group: dist.ProcessGroup | None = None,
        meta_group: dist.ProcessGroup | None = None,
    ) -> None:
        self.module_id = module_id
        self.micro_batch_idx = micro_batch_idx
        self.input_dict = input_dict or {}
        self.output_dict = output_dict or {}
        self.fn = fn
        self.streams = resolve_streams(stream, streams)
        self.stream = self.streams[0]
        self.enable_auto_free = True
        self.peer_rank = peer_rank
        self.group = group
        # Dedicated gloo (CPU) group used only for shape/metadata send-recv.
        # The peer's rank within this group differs from self.peer_rank (which
        # is relative to the NCCL pp `group`), so we translate via global ranks.
        self.meta_group = meta_group
        if meta_group is not None and group is not None:
            global_peer = dist.get_global_rank(group, peer_rank)
            self.meta_peer_rank = dist.get_group_rank(meta_group, global_peer)
        else:
            self.meta_peer_rank = peer_rank

    def retrieve_inputs(self) -> TensorsBySource:
        return {
            source: [ti.require_tensor(stream=self.stream) for ti in tensor_instances]
            for source, tensor_instances in self.input_dict.items()
        }

    def mark_inputs_used(self) -> None:
        event = self.stream.record_event()
        for inputs in self.input_dict.values():
            for inp in inputs:
                inp.register_usage_event(stream=self.stream, event=event)

    def register_outputs(self, outputs: TensorsWorksBySource) -> None:
        event = self.stream.record_event()
        for source, output_works_tensors in outputs.items():
            output_instances = self.output_dict[source]
            for (tensor, work), instance in zip(
                output_works_tensors, output_instances, strict=True
            ):
                if work is not None:
                    instance.register_readiness_work(work)
                if instance.tensor is not None and not instance.is_empty:
                    # A local backward can produce the first contribution on another stream.
                    destination = instance.require_tensor(
                        stream=self.stream, detach=False
                    )
                    instance.accumulate_tensor(tensor, self.stream)
                    # In-place accumulation publishes its own post-add event.
                    if instance.tensor is not destination:
                        instance.register_readiness_event(stream=self.stream)
                    continue
                instance.store(tensor, self.stream)
                instance.storage_instance.register_received_storage(
                    instance, self.stream
                )
                instance.register_readiness_event(stream=self.stream, event=event)

    def _register_dynamic_shape(
        self, instance: TensorInstance, shape: torch.Size
    ) -> None:
        assert instance.tensor_meta.dynamic_group_name is not None
        assert instance.dynamic_shape_manager is not None
        group_key = (
            instance.tensor_meta.dynamic_group_name,
            self.micro_batch_idx,
        )
        instance.dynamic_shape_manager.register_dynamic_group_shape(
            group_key,
            shape,
            source=(f"{self.stage_repr()} tensor_id={instance.id}"),
        )

    def send_shape_if_needed(
        self, tensor: torch.Tensor, instance: TensorInstance
    ) -> None:
        """Record ``tensor``'s dynamic shape locally (no P2P).

        Shapes are distributed through the route selected from the complete
        schedule. The send path only needs to ensure the local record exists.
        No-op unless ``instance`` needs shape inference.
        """
        if not instance.need_shape_inference():
            return
        self._register_dynamic_shape(instance, torch.Size(tensor.shape))

    def recv_shape(self, instance: TensorInstance) -> list[int] | torch.Size:
        """Return the allocation shape for a tensor about to be received.

        Resolves the dynamic shape from the scheduled Gloo receive, otherwise
        falls back to the static meta shape. Shared by the NCCL (``StageRecv``)
        and YCCL (``StageYCCLRecv``) recv paths.
        """
        if not instance.need_shape_inference():
            return instance.shape
        assert instance.tensor_meta.dynamic_group_name is not None
        assert instance.dynamic_shape_manager is not None
        group_key = (instance.tensor_meta.dynamic_group_name, self.micro_batch_idx)
        return instance.dynamic_shape_manager.ensure_shape(group_key)

    @abstractmethod
    def _run(self, input_dict: TensorsBySource) -> TensorsWorksBySource:
        raise NotImplementedError

    @abstractmethod
    def stage_repr(self) -> str:
        raise NotImplementedError

    def run(self) -> TensorsWorksBySource:
        with stage_streams(self.streams):
            with _record_stage(self.stage_repr):
                if self.debug_mode:
                    torch.zeros(1, device=self.stream.device)
                input_dict = self.retrieve_inputs()
                outputs = self._run(input_dict)
                self.mark_inputs_used()
                if outputs:
                    self.register_outputs(outputs)
                if self.debug_mode:
                    torch.zeros(1, device=self.stream.device)
                return outputs


class ActivationHook(torch.autograd.graph.saved_tensors_hooks):
    def __init__(self, stage_instance: _ModelStageInstanceBase) -> None:
        self.activations = [
            instance
            for instance in stage_instance.output_dict.get(SourceType.ACTIVATION, [])
            if isinstance(instance, TensorInstance)
        ]
        self.module_id = stage_instance.module_id
        self.micro_batch_idx = stage_instance.micro_batch_idx
        self.idx = 0
        self.stream = stage_instance.stream

        op_name = stage_instance.stage_meta.op_name
        if op_name in (VISION_EMBEDDING_TAG, VLM_INJECT_VISION_EMBEDDINGS_TAG):
            super().__init__(self.noop_pack_hook, self.noop_unpack_hook)
        else:
            super().__init__(self.pack_hook, self.unpack_hook)

    @cast(
        "Callable[[Callable[..., torch.Tensor | int]], Callable[..., torch.Tensor | int]]",
        torch.compiler.disable,
    )
    def pack_hook(self, x: torch.Tensor) -> torch.Tensor | int:
        x_detached = x.detach()
        if self.idx >= len(self.activations):
            # Eager fallback may save more tensors than the profiled graph.
            self.idx += 1
            return x_detached
        self.activations[self.idx].store(x_detached, self.stream)
        idx = self.idx
        self.idx += 1
        return idx

    @cast(
        "Callable[[Callable[..., torch.Tensor]], Callable[..., torch.Tensor]]",
        torch.compiler.disable,
    )
    def unpack_hook(self, packed: torch.Tensor | int) -> torch.Tensor:
        if isinstance(packed, torch.Tensor):
            return packed
        return self.activations[packed].require_tensor(self.stream)

    @staticmethod
    def noop_pack_hook(x: torch.Tensor) -> torch.Tensor:
        return x.detach()

    @staticmethod
    def noop_unpack_hook(x: torch.Tensor) -> torch.Tensor:
        return x


class StageForward(_ModelStageInstanceBase):
    def _store_tensor(
        self,
        tensor_instance: TensorInstance | CPUObjectInstance | ModuleInstance,
        tensor: Any,
    ) -> None:
        tensor_instance.store(tensor, self.stream)

    def register_outputs(
        self,
        outputs: StageValuesBySource,
        *,
        skip_output_ids: frozenset[int] = frozenset(),
    ) -> None:
        for tensor_instance, tensor in zip(
            self.output_dict[SourceType.FWD_OUTPUT],
            outputs[SourceType.FWD_OUTPUT],
            strict=True,
        ):
            self._register_output_shape(tensor_instance, tensor)
        super().register_outputs(outputs, skip_output_ids=skip_output_ids)

    def _register_output_shape(
        self,
        tensor_instance: TensorInstance | CPUObjectInstance | ModuleInstance,
        tensor: Any,
    ) -> None:
        if isinstance(tensor_instance, TensorInstance) and not isinstance(
            tensor, torch.Tensor
        ):
            raise TypeError(
                f"{self.stage_meta.op_name} stage {self.module_id} produced "
                f"{type(tensor).__name__} for tensor output "
                f"{tensor_instance.tensor_meta.id}"
            )
        # The selected producer sends the dynamic group's shape to exact consumers.
        # Other ranks only update their local copy here.
        if (
            isinstance(tensor_instance, TensorInstance)
            and tensor_instance.is_dynamic_shape_tensor()
        ):
            assert tensor_instance.tensor_meta.dynamic_group_name is not None
            assert tensor_instance.dynamic_shape_manager is not None
            group_key = (
                tensor_instance.tensor_meta.dynamic_group_name,
                self.micro_batch_idx,
            )
            tensor_instance.dynamic_shape_manager.register_dynamic_group_shape(
                group_key,
                tensor.shape,
                source=(
                    f"{self.stage_repr()} op={self.stage_meta.op_name} "
                    f"tensor_id={tensor_instance.id}"
                ),
            )

    def validate_ctx(self, ctx: StageContext) -> None:
        missing: list[str] = []
        if ctx.module is None:
            missing.append("module")
        if missing:
            self._fail_missing_ctx_attrs(ctx, missing)

    def drop_tensor_data(self, tensors: Sequence[torch.Tensor]) -> None:
        # Reference release precedes resource-reservation exit, so join side streams now.
        for stream in self.streams[1:]:
            self.stream.wait_stream(stream)
        for tensor in tensors:
            if not tensor.is_floating_point() and self.stage_meta.op_name in (
                GATED_DELTA_NET_TAG,
                GATED_DELTA_NET_2_TAG,
            ):
                continue
            if tensor.ndim > 0:
                self.tensor_operations.resolve(tensor).drop(tensor)

    def stage_repr(self) -> str:
        assert self.fn is not None
        return f"Forward {self.fn.__module__}.{self.fn.__qualname__} mbs_id={self.micro_batch_idx}"

    def _mark_param_inputs(
        self, input_with_grad: list[torch.Tensor], input_dict: StageValuesBySource
    ) -> list[bool]:
        """Flag which grad-requiring inputs are module parameters passed as args.

        A parameter reaches a param-less func stage as a plain tensor arg (e.g.
        ``down_proj`` into ``_swiglu_down_proj``). Its grad is a weight grad
        (``GRAD``), not an activation grad (``BWD_OUTPUT``). Identity is matched by
        storage pointer because ``TensorInstance.retrieve`` hands out fresh detached
        views for params, so the arg tensor and the ``PARAM`` input are different
        objects over the same storage.
        """
        param_inputs = input_dict.get(SourceType.PARAM, [])
        if not param_inputs:
            return [False] * len(input_with_grad)
        param_ptrs: set[int] = set()
        for param in param_inputs:
            if isinstance(param, torch.Tensor):
                param_ptrs.add(
                    self.tensor_operations.resolve(param).storage(param).data_ptr()
                )
        return [
            isinstance(inp, torch.Tensor)
            and self.tensor_operations.resolve(inp).storage(inp).data_ptr()
            in param_ptrs
            for inp in input_with_grad
        ]

    @contextmanager
    def _forward_rng(self, ctx: StageContext) -> Iterator[None]:
        state = ctx.rng_state
        is_recompute = state is not None
        device = self.stream.device
        devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices, enabled=is_recompute):
            if state is None:
                ctx.rng_state = (
                    torch.get_rng_state(),
                    torch.cuda.get_rng_state(device) if devices else None,
                )
            else:
                cpu_state, cuda_state = state
                torch.set_rng_state(cpu_state)
                if cuda_state is not None:
                    torch.cuda.set_rng_state(cuda_state, device)
            yield

    def _run(
        self,
        ctx: StageContext,
        input_dict: StageValuesBySource,
        *args: Any,
        **kwargs: Any,
    ) -> StageValuesBySource:
        inputs = [
            inp
            for inp in flatten_pytree_leaves(args) + flatten_pytree_leaves(kwargs)
            if isinstance(inp, torch.Tensor)
        ]
        # A repeated forward replaces this graph; release its hidden saves first.
        ctx.graph = None
        with self._forward_rng(ctx), ActivationHook(self):
            assert self.fn is not None
            outputs = self.fn(*args, **kwargs)
        outputs_wrapped = (
            list(outputs) if isinstance(outputs, (list, tuple)) else [outputs]
        )
        if ctx.masked_loss_scale_factor is not None:
            assert ctx.loss_output_index is not None
            outputs_wrapped[ctx.loss_output_index] = (
                outputs_wrapped[ctx.loss_output_index] * ctx.masked_loss_scale_factor
            )
        output_tensors = [
            output
            for output in outputs_wrapped
            if isinstance(output, torch.Tensor) and output.requires_grad
        ]
        outputs_wrapped_detached = [
            output.detach().requires_grad_(output.requires_grad)
            if isinstance(output, torch.Tensor)
            else output
            for output in outputs_wrapped
        ]
        if self.stage_requires_grad:
            input_with_grad = [input for input in inputs if input.requires_grad]
            input_shapes = [input.shape for input in input_with_grad]
            input_dtypes = [input.dtype for input in input_with_grad]
            input_is_param = self._mark_param_inputs(input_with_grad, input_dict)
            ctx.graph = AutogradGraphContext(
                input_with_grad,
                input_shapes,
                input_dtypes,
                output_tensors,
                input_is_param,
            )
        self.drop_tensor_data(output_tensors)
        if self.stage_requires_grad:
            self.drop_tensor_data(input_with_grad)

        outputs = {SourceType.FWD_OUTPUT: outputs_wrapped_detached}
        return outputs


class StageForwardNoGrad(StageForward):
    """Forward pass with no gradient tracking.

    Detaches inputs and runs under ``torch.no_grad()``.  No autograd graph
    or ``ActivationHook`` is created since there is no corresponding backward.
    """

    def maybe_free_inputs(self) -> None:
        return

    def _run(
        self,
        ctx: StageContext,
        input_dict: StageValuesBySource,
        *args: Any,
        **kwargs: Any,
    ) -> StageValuesBySource:
        inputs = [
            inp.detach().requires_grad_(False)
            for inp in input_dict[SourceType.FWD_OUTPUT]
            if isinstance(inp, torch.Tensor)
        ]
        with torch.no_grad():
            assert self.fn is not None
            outputs = self.fn(*args, **kwargs)

        outputs_wrapped = (
            list(outputs) if isinstance(outputs, (list, tuple)) else [outputs]
        )
        if ctx.masked_loss_scale_factor is not None:
            assert ctx.loss_output_index is not None
            outputs_wrapped[ctx.loss_output_index] = (
                outputs_wrapped[ctx.loss_output_index] * ctx.masked_loss_scale_factor
            )
        output_tensors = [
            out
            for out in outputs_wrapped
            if isinstance(out, torch.Tensor) and out.requires_grad
        ]
        ctx.graph = AutogradGraphContext(
            inputs,
            [inp.shape for inp in inputs],
            [inp.dtype for inp in inputs],
            output_tensors,
        )
        for input in inputs:
            input.data = torch.empty(0, dtype=input.dtype, device=input.device)

        return {SourceType.FWD_OUTPUT: outputs_wrapped}


class StageBackward(_ModelStageInstanceBase):
    def _store_tensor(
        self,
        tensor_instance: TensorInstance | CPUObjectInstance | ModuleInstance,
        tensor: Any,
    ) -> None:
        if (
            isinstance(tensor_instance, TensorInstance)
            and tensor_instance.tensor_meta.source == SourceType.GRAD
        ):
            tensor_instance.accumulate_tensor(tensor, self.stream)
        else:
            tensor_instance.store(tensor, self.stream)

    def stage_repr(self) -> str:
        assert self.fn is not None
        return f"Backward {self.fn.__module__}.{self.fn.__qualname__} mbs_id={self.micro_batch_idx}"

    def maybe_free_inputs(self) -> None:
        for source, inputs in self.input_dict.items():
            if source != SourceType.PARAM:
                for input in inputs:
                    input.maybe_free_storage(drop=True)

    def init_fwd_inputs_data(
        self,
        fwd_inputs: Sequence[torch.Tensor],
        fwd_inputs_shapes: Sequence[torch.Size],
        fwd_inputs_dtypes: Sequence[torch.dtype],
    ) -> None:
        for input, shape, dtype in zip(
            fwd_inputs, fwd_inputs_shapes, fwd_inputs_dtypes, strict=True
        ):
            if input.numel() == 0:
                input.data = torch.empty(1, dtype=dtype, device=input.device).expand(
                    shape
                )

    def drop_fwd_inputs_data(self, fwd_inputs: Sequence[torch.Tensor]) -> None:
        for input in fwd_inputs:
            # if input.is_floating_point():
            input.data = torch.empty(0, dtype=input.dtype, device=input.device)

    def init_fwd_inputs_grads(self, act_inputs: Sequence[torch.Tensor]) -> None:
        # Pre-seed each activation input's grad with its BWD_OUTPUT holder so
        # autograd accumulates directly into the P2P send buffer. Only activation
        # inputs get a holder; param-arg inputs' grads are weight grads (GRAD) and
        # are collected separately, so they are excluded here to keep the coupling
        # aligned (this is what fixes ``len(BWD_OUTPUT) != len(fwd_inputs)``).
        outputs = tuple[Tensor | Any | None, ...](
            output_instance.retrieve(stream=self.stream)
            for output_instance in self.output_dict[SourceType.BWD_OUTPUT]
        )
        if len(outputs) > 0:
            # couple grad holders with gradients
            for input, output in zip(act_inputs, outputs, strict=True):
                if output is None:
                    continue
                if not isinstance(output, RaggedShardDTensor):
                    input.grad = output

    def register_gradw_resources(self, ctx: StageContext) -> list[torch.Tensor]:
        ctx.gradw_funcs = []
        ctx.gradw_specs = []
        grad_w_activations: list[torch.Tensor] = []
        roots: list[torch.nn.Module] = []
        if isinstance(ctx.module, torch.nn.Module):
            roots.append(ctx.module)
        roots.extend(ctx.aux_modules)
        for root in roots:
            for inner_module in root.modules():
                if isinstance(inner_module, ModuleDX):
                    entries = inner_module.gradw_kwargs
                    if entries is None:
                        raise RuntimeError(
                            "Grad-W metadata is unavailable during backward"
                        )
                    kwargs = entries.pop(0)
                    grad_w_activations.extend(kwargs["inputs"])
                    ctx.gradw_funcs.append(kwargs["grad_w_func"])
                    ctx.gradw_specs.append(kwargs["grad_w_spec"])
        return grad_w_activations

    def validate_ctx(self, ctx: StageContext) -> None:
        missing: list[str] = []
        if ctx.module is None:
            missing.append("module")
        if ctx.graph is None:
            missing.append("graph")
        if missing:
            self._fail_missing_ctx_attrs(ctx, missing)

    def _run(
        self,
        ctx: StageContext,
        input_dict: StageValuesBySource,
        *args: Any,
        **kwargs: Any,
    ) -> StageValuesBySource:
        graph = ctx.graph
        assert graph is not None
        fwd_inputs = graph.graph_inputs
        is_param = graph.input_is_param or [False] * len(fwd_inputs)
        fwd_inputs_shapes = graph.input_shapes
        fwd_inputs_dtypes = graph.input_dtypes
        graph_tensors = graph.graph_outputs
        grad_outputs = input_dict[SourceType.BWD_OUTPUT]
        ctx.graph = None

        graph_tensors_with_grad = []
        grads = []

        self.init_fwd_inputs_data(fwd_inputs, fwd_inputs_shapes, fwd_inputs_dtypes)
        # Split grad-requiring forward inputs: activation-input grads are sent
        # upstream (BWD_OUTPUT), param-arg input grads are weight grads (GRAD).
        # This mirrors the meta-time ``_split_input_grads`` routing; without it a
        # parameter passed as a tensor arg lands in BWD_OUTPUT and its grad is
        # P2P-sent upstream instead of reaching the optimizer.
        grad_inputs = [
            (inp, param)
            for inp, param in zip(fwd_inputs, is_param, strict=True)
            if inp.requires_grad
        ]
        act_inputs = [inp for inp, param in grad_inputs if not param]
        param_arg_inputs = [inp for inp, param in grad_inputs if param]

        self.init_fwd_inputs_grads(act_inputs)
        grad_instances = self.input_dict[SourceType.BWD_OUTPUT]
        for tensor, grad_output, grad_instance in zip(
            graph_tensors, grad_outputs, grad_instances, strict=True
        ):
            assert isinstance(grad_instance, TensorInstance)
            if tensor.requires_grad:
                if tensor.numel() == 0:
                    tensor.data = torch.empty(
                        1, dtype=grad_output.dtype, device=grad_output.device
                    ).expand(grad_output.shape)
                graph_tensors_with_grad.append(tensor)
                grads.append(grad_output)
                if grad_output is not None and tensor.shape != grad_output.shape:
                    raise RuntimeError(
                        f"{self.stage_repr()} stage_id={self.module_id} got gradient "
                        f"tensor_id={grad_instance.id} shape={tuple(grad_output.shape)} "
                        f"for graph output shape={tuple(tensor.shape)}; dynamic_group="
                        f"{grad_instance.tensor_meta.dynamic_group_name!r}, "
                        f"runtime_instance_shape={tuple(grad_instance.shape)}"
                    )

        torch.autograd.backward(graph_tensors_with_grad, grads)
        outputs = tuple(inp.grad for inp in act_inputs if inp.grad is not None)
        param_arg_grads = [inp.grad for inp in param_arg_inputs if inp.grad is not None]

        for inp in (*act_inputs, *param_arg_inputs):
            inp.grad = None

        grad_w_activations = self.register_gradw_resources(ctx)
        param_grads = []
        for param_instance in self.input_dict[SourceType.PARAM]:
            assert isinstance(param_instance, TensorInstance)
            assert param_instance.tensor is not None
            if param_instance.tensor.grad is not None:
                param_grads.append(param_instance.tensor.grad)
                param_instance.tensor.grad = None

        outputs_dict: StageValuesBySource = {
            SourceType.GRAD_W_ACTIVATION: grad_w_activations,
            SourceType.BWD_OUTPUT: outputs,
            # Module-owned param grads first (from input_dict[PARAM]), then grads of
            # params passed as args; this order matches how the meta builds
            # outputs_meta_dict[GRAD] (parameters() grads, then _split_input_grads).
            SourceType.GRAD: [*param_grads, *param_arg_grads],
        }

        self.drop_fwd_inputs_data((*act_inputs, *param_arg_inputs))
        return outputs_dict


class StageGradW(_ModelStageInstanceBase):
    def _store_tensor(
        self,
        tensor_instance: TensorInstance | CPUObjectInstance | ModuleInstance,
        tensor: Any,
    ) -> None:
        assert isinstance(tensor_instance, TensorInstance)
        tensor_instance.accumulate_tensor(tensor, self.stream)

    def validate_ctx(self, ctx: StageContext) -> None:
        # These are produced by StageBackward and consumed by StageGradW.
        if len(ctx.gradw_funcs) != len(ctx.gradw_specs):
            raise RuntimeError(
                f"{type(self).__name__} invalid gradw context: "
                f"len(gradw_funcs)={len(ctx.gradw_funcs)} "
                f"!= len(gradw_specs)={len(ctx.gradw_specs)} "
                f"(module_id={ctx.stage_id}, micro_batch_idx={ctx.micro_batch_idx})."
            )

    def _run(
        self,
        ctx: StageContext,
        input_dict: StageValuesBySource,
        *args: Any,
        **kwargs: Any,
    ) -> StageValuesBySource:
        outputs_list: list[torch.Tensor] = []
        gradw_funcs = ctx.gradw_funcs
        gradw_specs = ctx.gradw_specs
        inputs = input_dict[SourceType.GRAD_W_ACTIVATION]

        offset = 0
        for func, spec in zip(gradw_funcs, gradw_specs, strict=True):
            num_inputs = spec["num_inputs"]
            num_outputs = spec["num_outputs"]
            input_tensor, grad_output = inputs[offset : offset + num_inputs]
            outputs = func(input_tensor, grad_output)
            assert len(outputs) == num_outputs, (
                f"Expected {num_outputs} outputs, got {len(outputs)}"
            )
            outputs_list.extend(outputs)
            offset += num_inputs
        ctx.gradw_funcs = []
        ctx.gradw_specs = []
        result: StageValuesBySource = {
            SourceType.GRAD: outputs_list,
        }
        return result


class StageSend(_P2PStageInstanceBase):
    def stage_repr(self) -> str:
        local_rank = dist.get_rank()
        peer_rank = (
            dist.get_global_rank(self.group, self.peer_rank)
            if self.group is not None
            else self.peer_rank
        )
        return f"Send from {local_rank} to {peer_rank} mbs_id={self.micro_batch_idx}"

    def _run(self, input_dict: TensorsBySource) -> TensorsWorksBySource:
        for inputs, inputs_inst in zip(
            input_dict.values(), self.input_dict.values(), strict=True
        ):
            for inp, inp_inst in zip(inputs, inputs_inst, strict=True):
                self.send_shape_if_needed(inp, inp_inst)
                work = dist.isend(inp, group_dst=self.peer_rank, group=self.group)
                inp_inst.register_readiness_work(work)
        return {}


class StageRecv(_P2PStageInstanceBase):
    def stage_repr(self) -> str:
        local_rank = dist.get_rank()
        peer_rank = (
            dist.get_global_rank(self.group, self.peer_rank)
            if self.group is not None
            else self.peer_rank
        )
        return f"Recv from {peer_rank} to {local_rank} mbs_id={self.micro_batch_idx}"

    def _run(self, input_dict: TensorsBySource) -> TensorsWorksBySource:
        outputs: TensorsWorksBySource = defaultdict(list)
        for source, outputs_instances in self.output_dict.items():
            for outputs_instance in outputs_instances:
                shape = self.recv_shape(outputs_instance)
                output = torch.empty(
                    size=shape,
                    dtype=outputs_instance.dtype,
                    device=outputs_instance.device.type,
                )
                if output.is_floating_point() and outputs_instance.grad is not None:
                    output.requires_grad_(True)
                work = dist.irecv(output, group_src=self.peer_rank, group=self.group)
                outputs[source].append((output, work))
        return outputs


# (torch.Size([8792, 1152]), torch.bfloat16)
class StageYCCLSend(_P2PStageInstanceBase):
    def __init__(
        self,
        module_id: str,
        micro_batch_idx: int,
        input_dict: TensorInstancesBySource | None,
        output_dict: TensorInstancesBySource | None,
        fn: Callable[..., Any] | None = None,
        stream: torch.cuda.Stream | tuple[torch.cuda.Stream, ...] | None = None,
        streams: tuple[torch.cuda.Stream, ...] | list[torch.cuda.Stream] | None = None,
        *,
        peer_rank: int = 0,
        group: dist.ProcessGroup | None = None,
        meta_group: dist.ProcessGroup | None = None,
        yccl_send: YcclSend | None = None,
    ) -> None:
        super().__init__(
            module_id,
            micro_batch_idx,
            input_dict,
            output_dict,
            fn,
            stream,
            streams,
            peer_rank=peer_rank,
            group=group,
            meta_group=meta_group,
        )
        self.yccl_send = yccl_send

    def stage_repr(self) -> str:
        local_rank = dist.get_rank()
        peer_rank = (
            dist.get_global_rank(self.group, self.peer_rank)
            if self.group is not None
            else self.peer_rank
        )
        return (
            f"YCCL Send from {local_rank} to {peer_rank} mbs_id={self.micro_batch_idx}"
        )

    def _run(self, input_dict: TensorsBySource) -> TensorsWorksBySource:
        for inputs, inputs_inst in zip(
            input_dict.values(), self.input_dict.values(), strict=True
        ):
            for inp, inp_inst in zip(inputs, inputs_inst, strict=True):
                self.send_shape_if_needed(inp, inp_inst)
                assert self.yccl_send is not None
                self.yccl_send(inp, self.peer_rank)
        return {}


class StageYCCLRecv(_P2PStageInstanceBase):
    def __init__(
        self,
        module_id: str,
        micro_batch_idx: int,
        input_dict: TensorInstancesBySource | None,
        output_dict: TensorInstancesBySource | None,
        fn: Callable[..., Any] | None = None,
        stream: torch.cuda.Stream | tuple[torch.cuda.Stream, ...] | None = None,
        streams: tuple[torch.cuda.Stream, ...] | list[torch.cuda.Stream] | None = None,
        *,
        peer_rank: int = 0,
        group: dist.ProcessGroup | None = None,
        meta_group: dist.ProcessGroup | None = None,
        yccl_recv: YcclRecv | None = None,
    ) -> None:
        super().__init__(
            module_id,
            micro_batch_idx,
            input_dict,
            output_dict,
            fn,
            stream,
            streams,
            peer_rank=peer_rank,
            group=group,
            meta_group=meta_group,
        )
        self.yccl_recv = yccl_recv

    def stage_repr(self) -> str:
        local_rank = dist.get_rank()
        peer_rank = (
            dist.get_global_rank(self.group, self.peer_rank)
            if self.group is not None
            else self.peer_rank
        )
        return (
            f"YCCLRecv from {peer_rank} to {local_rank} mbs_id={self.micro_batch_idx}"
        )

    def _run(self, input_dict: TensorsBySource) -> TensorsWorksBySource:
        outputs: TensorsWorksBySource = defaultdict(list)
        for source, outputs_instances in self.output_dict.items():
            for outputs_instance in outputs_instances:
                shape = self.recv_shape(outputs_instance)
                output = torch.empty(
                    size=shape,
                    dtype=outputs_instance.dtype,
                    device=outputs_instance.device.type,
                )
                if output.is_floating_point() and outputs_instance.grad is not None:
                    output.requires_grad_(True)
                assert self.yccl_recv is not None
                self.yccl_recv(output, self.peer_rank)
                outputs[source].append((output, None))
        return outputs


class StageUnshard(_FSDPStageInstanceBase):
    def _store_tensor(
        self,
        tensor_instance: TensorInstance | CPUObjectInstance | ModuleInstance,
        tensor: Any,
    ) -> None:
        return

    def stage_repr(self) -> str:
        return f"Unshard {self.module_id} mbs_id={self.micro_batch_idx}"

    def _run(self) -> dict[SourceType, list[torch.Tensor | None]] | None:
        if self.fsdp_provider is None:
            return self.retrieve_inputs()
        self.retrieve_inputs()
        transition = self.fsdp_provider.all_gather()
        self.refresh_fsdp_bindings(transition)
        return None


class StageReshard(_FSDPStageInstanceBase):
    def stage_repr(self) -> str:
        return f"Reshard {self.module_id} mbs_id={self.micro_batch_idx}"

    def _run(self) -> dict[SourceType, list[torch.Tensor | None]] | None:
        if self.fsdp_provider is None:
            return {}
        for inputs in self.input_dict.values():
            for input in inputs:
                input.wait_usage_events(stream=self.stream)
        transition = self.fsdp_provider.reshard()
        self.refresh_fsdp_bindings(transition)
        return None


class StageReduce(_FSDPStageInstanceBase):
    def stage_repr(self) -> str:
        return f"Reduce {self.module_id} mbs_id={self.micro_batch_idx}"

    def _store_tensor(
        self,
        tensor_instance: TensorInstance | CPUObjectInstance | ModuleInstance,
        tensor: Any,
    ) -> None:
        return

    def collect_accumulated_gradients(self) -> tuple[FSDPGradientInput, ...]:
        if self.fsdp_bindings is None:
            raise RuntimeError("FSDP Reduce has no runtime binding map")
        assert self.fsdp_provider is not None
        return self.fsdp_bindings.collect_accumulated_gradients(
            self.fsdp_provider.stream_compute
        )

    def _run(self) -> dict[SourceType, list[torch.Tensor | None]] | None:
        if self.fsdp_provider is None:
            return self.retrieve_inputs()
        gradients = self.collect_accumulated_gradients()
        self.fsdp_provider.validate_accumulated_gradients(gradients)
        self.fsdp_provider.prepare_reduce()
        self.fsdp_provider.assign_accumulated_gradients(
            gradients, stream=self.fsdp_provider.stream_compute
        )
        transition = self.fsdp_provider.reduce_scatter()
        self.refresh_fsdp_bindings(transition)
        assert self.fsdp_bindings is not None
        self.fsdp_bindings.release_accumulated_gradients(
            self.fsdp_provider.stream_compute
        )
        self.fsdp_bindings.register_readiness_event(self.stream)
        return None


type StageInstance = (
    _ModelStageInstanceBase
    | _FSDPStageInstanceBase
    | _P2PStageInstanceBase
    | StageOptimizer
)

type_to_stage_cls: dict[StageType, type[StageInstance]] = {
    StageType.FORWARD: StageForward,
    StageType.FORWARD_NO_GRAD: StageForwardNoGrad,
    StageType.BACKWARD: StageBackward,
    StageType.GRAD_W: StageGradW,
    StageType.SEND: StageSend,
    StageType.RECV: StageRecv,
    StageType.UNSHARD: StageUnshard,
    StageType.RESHARD: StageReshard,
    StageType.REDUCE: StageReduce,
    StageType.YCCL_SEND: StageYCCLSend,
    StageType.YCCL_RECV: StageYCCLRecv,
}
