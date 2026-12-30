import itertools
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch.utils._pytree import tree_flatten

from ydt_core.experimental.distributed.pipeline_parallel.common import (
    CROSS_ENTROPY_TAG,
    LM_HEAD_TAG,
    MTP_LOSS_TAG,
    ModuleId,
    SourceType,
    StageType,
)
from ydt_core.experimental.distributed.pipeline_parallel.resources import ResourceInput
from ydt_core.experimental.distributed.pipeline_parallel.utils import (
    get_storage,
    list_wrap_tensor,
    materialize,
)

from .meta import (
    CollectionMeta,
    CPUObjectMeta,
    MetaList,
    ModuleMeta,
    ObjectMeta,
    StageMeta,
    TensorMeta,
)
from .utils import FuncWrapper


class ObjectIdGenerator:
    def __init__(self, tag_name: str) -> None:
        self._counter = itertools.count(1)
        self._tag_name = tag_name

        # Fallback storage for built-ins (lists, dicts, etc.)
        # Structure: { memory_address_int: (object_reference, custom_id) }
        self._builtin_registry: dict[int, tuple[object, int]] = {}
        self.expert_id = -1

    def get_object_uid(self, obj: object) -> int:
        # --- ATTEMPT 1: The Tagging Strategy (Efficient) ---
        # Try to read the tag directly from the object
        if hasattr(obj, self._tag_name):
            uid = getattr(obj, self._tag_name)
            if not isinstance(uid, int):
                raise TypeError(f"Invalid metadata ID {uid!r}")
            return uid

        # If no tag exists, we try to SET the tag.
        # This works for 99% of custom classes.
        new_uid = next(self._counter)
        try:
            setattr(obj, self._tag_name, new_uid)
            return new_uid

        except AttributeError:
            # --- ATTEMPT 2: The Anchor Strategy (For Built-ins) ---
            # If we reach here, it's a built-in (list, dict, etc.)
            # We cannot write to it, so we must store it externally.

            mem_addr = id(obj)

            # Check if we are already holding this exact object in our registry
            if mem_addr in self._builtin_registry:
                stored_obj, stored_uid = self._builtin_registry[mem_addr]

                # Sanity check: Ensure it is actually the same object
                # (Conceptually impossible to fail here because we hold the ref,
                # but good for sanity)
                if stored_obj is obj:
                    return stored_uid

            # If it's a new built-in we haven't seen:
            # Note: We reuse the ID generated in the 'try' block above unique logic
            # OR generate a new one if strictly necessary.
            # In this flow, 'new_uid' was already pulled from counter but not used.

            # We SAVE the object to prevent it from dying.
            # This forces Python to keep the memory address occupied,
            # ensuring no future object can reuse this ID while this generator exists.
            self._builtin_registry[mem_addr] = (obj, new_uid)
            return new_uid


@dataclass(frozen=True)
class PPMetaObjectsInfo:
    modules_meta: dict[ModuleId, ModuleMeta]
    # Keyed by ``(stage_id, StageType)``: ``stage_id`` is unique per
    # forward call site so two invocations of the same module land on
    # distinct entries. ``stage_meta.module_id`` points back to the
    # module instance that owns the parameters.
    pp_stages_meta: dict[tuple[str, StageType], StageMeta]
    storage_id_to_tensor_meta_id: dict[int, list[int]]
    id_to_tensor_meta: dict[int, TensorMeta]
    id_to_cpu_object_meta: dict[int, CPUObjectMeta]
    parallelism: dict[str, Any] | None = None
    loss_tensor_id: int | None = None

    def get_loss_tensor_meta(self) -> TensorMeta:
        if self.loss_tensor_id is None:
            raise ValueError("PP metadata has no loss identity; regenerate meta info")
        loss = self.id_to_tensor_meta.get(self.loss_tensor_id)
        if (
            loss is None
            or loss.shape
            or not loss.is_floating_point
            or loss.source != SourceType.FWD_OUTPUT
            or loss.producer_stage is None
            or loss.producer_stage[1] != StageType.FORWARD
        ):
            raise ValueError("PP loss must be a registered scalar forward output")
        stage = self.pp_stages_meta.get(loss.producer_stage)
        if stage is None or loss not in stage.outputs_meta_dict.get(
            SourceType.FWD_OUTPUT, []
        ):
            raise ValueError("PP loss is absent from its producing stage outputs")
        return loss

    def get_module_meta(self, module_id: ModuleId) -> ModuleMeta:
        assert module_id in self.modules_meta, (
            f"module meta with key {module_id} not found"
        )
        return self.modules_meta[module_id]

    def get_stage_meta(self, stage_id: str, type: StageType) -> StageMeta:
        assert (stage_id, type) in self.pp_stages_meta, (
            f"stage meta with key {(stage_id, type)} not found"
        )
        return self.pp_stages_meta[(stage_id, type)]

    def get_tensor_meta(self, tensor_id: int) -> TensorMeta:
        assert tensor_id in self.id_to_tensor_meta, (
            f"tensor meta with key {tensor_id} not found"
        )
        return self.id_to_tensor_meta[tensor_id]

    def get_cpu_object_meta(self, object_id: int) -> CPUObjectMeta:
        assert object_id in self.id_to_cpu_object_meta, (
            f"cpu object meta with key {object_id} not found"
        )
        return self.id_to_cpu_object_meta[object_id]

    def get_tensor_ids_by_storage(self, storage_id: int) -> list[int]:
        return self.storage_id_to_tensor_meta_id[storage_id]

    def get_tensor_metas_by_storage(self, storage_id: int) -> list[TensorMeta]:
        tensor_meta_ids = self.get_tensor_ids_by_storage(storage_id)
        return [self.get_tensor_meta(id) for id in tensor_meta_ids]

    def id_in_module_meta(self, module_id: ModuleId) -> bool:
        return module_id in self.modules_meta

    def id_in_stages_meta(self, stage_id: str, type: StageType) -> bool:
        return (stage_id, type) in self.pp_stages_meta

    def id_in_tensors_meta(self, tensor_id: int) -> bool:
        return tensor_id in self.id_to_tensor_meta

    def id_in_storages_meta(self, storage_id: int) -> bool:
        return storage_id in self.storage_id_to_tensor_meta_id

    def storage_items(self) -> Iterator[tuple[int, list[int]]]:
        yield from self.storage_id_to_tensor_meta_id.items()

    def tensor_meta_items(self) -> Iterator[tuple[int, TensorMeta]]:
        yield from self.id_to_tensor_meta.items()

    def module_meta_items(self) -> Iterator[tuple[ModuleId, ModuleMeta]]:
        yield from self.modules_meta.items()

    def stages_meta_items(
        self,
    ) -> Iterator[tuple[tuple[str, StageType], StageMeta]]:
        yield from self.pp_stages_meta.items()

    def cpu_object_meta_items(self) -> Iterator[tuple[int, CPUObjectMeta]]:
        yield from self.id_to_cpu_object_meta.items()


class MetaObjectManager:
    """Central manager for all metadata objects in the pipeline parallelism.

    This class manages metadata for modules, tensors, and pipeline stages, providing
    methods to create, retrieve, and link these metadata objects. It maintains the
    relationships between different components of the pipeline parallelism execution.
    """

    def __init__(self) -> None:
        self.modules_meta: OrderedDict[ModuleId, ModuleMeta] = OrderedDict()

        # Keyed by ``(stage_id, StageType)``; see ``PPMetaObjectsInfo``.
        self.pp_stages_meta: OrderedDict[tuple[str, StageType], StageMeta] = (
            OrderedDict()
        )
        self.storage_id_to_tensor_meta_id: defaultdict[int, list[int]] = defaultdict(
            list
        )
        self.id_to_tensor_meta: dict[int, TensorMeta] = {}
        self.id_to_cpu_object_meta: dict[int, CPUObjectMeta] = {}
        self.local_world_size: int | None = None
        self.parallelism: dict[str, Any] | None = None

        # Separate generators for different types of meta objects
        self.tensor_id_generator = ObjectIdGenerator("_pp_tensor_id")
        self.module_id_generator = ObjectIdGenerator("_pp_module_id")
        self.object_id_generator = ObjectIdGenerator("_pp_cpu_object_id")

    def create_tensor_metadata(
        self, tensor: torch.Tensor, source: SourceType
    ) -> TensorMeta:
        tensor_id = self.tensor_id_generator.get_object_uid(tensor)
        if tensor_id in self.id_to_tensor_meta:
            return self.id_to_tensor_meta[tensor_id]
        else:
            if tensor.is_meta:
                storage_id = self.tensor_id_generator.get_object_uid(tensor)
            else:
                storage_id = self.tensor_id_generator.get_object_uid(
                    get_storage(tensor)
                )
            tensor_meta = TensorMeta(
                tensor,
                tensor.device,
                id=tensor_id,
                storage_id=storage_id,
                source=source,
            )
            self.storage_id_to_tensor_meta_id[storage_id].append(tensor_id)
            self.id_to_tensor_meta[tensor_id] = tensor_meta
            return tensor_meta

    def is_tensor_metadata_registered(self, tensor: torch.Tensor) -> bool:
        tensor_id = self.tensor_id_generator.get_object_uid(tensor)
        return tensor_id in self.id_to_tensor_meta

    def delete_tensor_metadata(self, tensor_meta: TensorMeta) -> None:
        assert tensor_meta.storage_id is not None
        self.id_to_tensor_meta.pop(tensor_meta.id, None)
        self.storage_id_to_tensor_meta_id[tensor_meta.storage_id].remove(tensor_meta.id)
        if not self.storage_id_to_tensor_meta_id[tensor_meta.storage_id]:
            del self.storage_id_to_tensor_meta_id[tensor_meta.storage_id]

    def create_cpu_object_metadata(
        self,
        object: Any,
        args: list[Any] | None = None,
        kwargs: dict[str, Any] | None = None,
        object_tag: str | None = None,
    ) -> CPUObjectMeta:
        # Identity (uid) is taken from the object as given -- a ScalarProxy is a
        # distinct object, so its uid links the value across every var_name it
        # flows under. The stored value is materialized, though: proxies must
        # never persist into metadata (dynamically-created proxy types aren't
        # picklable, and the runtime injection path supplies real values whose
        # type must match ``cls``).
        object_id = self.object_id_generator.get_object_uid(object)
        if object_id in self.id_to_cpu_object_meta:
            return self.id_to_cpu_object_meta[object_id]
        else:
            stored = materialize(object)
            cpu_object_meta = CPUObjectMeta(
                stored,
                id=object_id,
                cls=type(stored),
                args=args,
                kwargs=kwargs,
                object_tag=object_tag,
                local_world_size=self.local_world_size,
            )
            self.id_to_cpu_object_meta[object_id] = cpu_object_meta
            return cpu_object_meta

    def create_module_metadata(
        self,
        module: torch.nn.Module,
        module_cls: type[torch.nn.Module],
        args: Sequence[Any],
        kwargs: dict[str, Any],
        physical_resource: ResourceInput,
        op_name: str | None = None,
        enable_gradw: bool = False,
    ) -> ModuleMeta:
        module_id = str(self.module_id_generator.get_object_uid(module))
        if module_id in self.modules_meta:
            return self.modules_meta[module_id]
        else:
            is_wrapped_func = isinstance(module, FuncWrapper)
            if isinstance(module, FuncWrapper):
                op_name = module.pp_op_name
                if module.pp_physical_resource is not None:
                    physical_resource = module.pp_physical_resource
            module_meta = ModuleMeta(
                module_cls,
                args,
                kwargs,
                physical_resource,
                id=module_id,
                module_kind="wrapped_func" if is_wrapped_func else "nn_module",
                op_name=op_name,
                enable_gradw=enable_gradw,
            )
            self.modules_meta[module_id] = module_meta
            return module_meta

    def get_tensor_metadata(self, tensor: torch.Tensor) -> TensorMeta:
        tensor_id = self.tensor_id_generator.get_object_uid(tensor)
        try:
            assert tensor_id in self.id_to_tensor_meta, (
                f"Tensor {tensor} is not registered"
            )
        except AssertionError:
            raise ValueError(f"Tensor {tensor} is not registered") from None
        return self.id_to_tensor_meta[tensor_id]

    def get_cpu_object_metadata(self, object: Any) -> CPUObjectMeta:
        object_id = self.object_id_generator.get_object_uid(object)
        assert object_id in self.id_to_cpu_object_meta, (
            f"CPU object {object} is not registered"
        )
        return self.id_to_cpu_object_meta[object_id]

    def get_module_metadata(self, module: torch.nn.Module) -> ModuleMeta:
        module_id = str(self.module_id_generator.get_object_uid(module))
        assert module_id in self.modules_meta, f"Module {module} is not registered"
        return self.modules_meta[module_id]

    def is_module_registered(self, module: torch.nn.Module) -> bool:
        module_id = str(self.module_id_generator.get_object_uid(module))
        return module_id in self.modules_meta

    def create_tensor_meta_list(
        self, tensors: Sequence[torch.Tensor] | torch.Tensor, source: SourceType
    ) -> list[TensorMeta]:
        return [
            self.create_tensor_metadata(tensor, source)
            for tensor in list_wrap_tensor(tensors)
        ]

    def create_meta_list(self, objects: Sequence[Any], source: SourceType) -> MetaList:
        return [self.create_object_metadata(object, source) for object in objects]

    def get_meta_list(self, objects: Sequence[Any]) -> MetaList:
        return [self.get_object_metadata(object) for object in objects]

    def get_object_metadata(
        self, object: Any
    ) -> TensorMeta | ModuleMeta | CPUObjectMeta:
        if isinstance(object, torch.Tensor):
            return self.get_tensor_metadata(object)
        elif isinstance(object, torch.nn.Module):
            return self.get_module_metadata(object)
        else:
            return self.create_cpu_object_metadata(object)

    def get_collection_meta(self, collection: Any) -> Any:
        """Recursively retrieve metadata for all objects inside any collection.

        Handles lists, tuples, dicts, and nested structures, as well as bare
        tensors, modules, and CPU objects. The collection structure is preserved.
        """
        if isinstance(collection, torch.Tensor):
            return self.get_tensor_metadata(collection)
        if isinstance(collection, torch.nn.Module):
            return self.get_module_metadata(collection)
        if isinstance(collection, (list, tuple)):
            return type(collection)(
                self.get_collection_meta(item) for item in collection
            )
        if isinstance(collection, dict):
            return {k: self.get_collection_meta(v) for k, v in collection.items()}
        return self.create_cpu_object_metadata(collection)

    def build_collection_meta(self, collection: Any) -> CollectionMeta:
        """Flatten ``collection`` (pytree) into leaf ``*Meta`` + reconstruction spec.

        Each leaf is resolved to its ``TensorMeta`` / ``ModuleMeta`` /
        ``CPUObjectMeta`` via :meth:`get_object_metadata`; the ``spec`` captures
        the nested structure (incl. registered dataclasses) for
        ``tree_unflatten`` at runtime.
        """
        leaves, spec = tree_flatten(collection)
        leaf_metas = [self.get_object_metadata(leaf) for leaf in leaves]
        return CollectionMeta(leaf_metas, spec)

    def create_object_metadata(
        self, object: Any, source: SourceType
    ) -> TensorMeta | ModuleMeta | CPUObjectMeta:
        if isinstance(object, torch.Tensor):
            return self.create_tensor_metadata(object, source)
        elif isinstance(object, torch.nn.Module):
            return self.get_module_metadata(object)
        else:
            return self.create_cpu_object_metadata(object)

    def get_tensor_meta_list(
        self, tensors: Sequence[torch.Tensor] | torch.Tensor
    ) -> list[TensorMeta]:
        return [
            self.get_tensor_metadata(tensor) for tensor in list_wrap_tensor(tensors)
        ]

    def get_stage_meta(self, stage_id: str, type: StageType) -> StageMeta:
        return self.pp_stages_meta[(stage_id, type)]

    def get_tensor_metas_from_ids(self, ids: list[int]) -> list[TensorMeta]:
        return [self.id_to_tensor_meta[id] for id in ids]

    def register_consumer_stage(
        self, tensor_metas: Sequence[ObjectMeta], stage_id: str, type: StageType
    ) -> None:
        for tensor_meta in tensor_metas:
            tensor_meta.add_consumer_stage((stage_id, type))

    def register_producer_stage(
        self, tensor_metas: Sequence[ObjectMeta], stage_id: str, type: StageType
    ) -> None:
        for tensor_meta in tensor_metas:
            tensor_meta.add_producer_stage((stage_id, type))

    def create_graph_stage(
        self,
        stage_id: str,
        module_id: ModuleId,
        type: StageType,
        inputs_meta_dict: dict[SourceType, MetaList],
        outputs_meta_dict: dict[SourceType, MetaList],
        args_meta: CollectionMeta,
        kwargs_meta: CollectionMeta,
        fn: Callable[..., Any] | None = None,
        move_to_first: bool = False,
        physical_resources: ResourceInput = None,
    ) -> None:
        pp_module_meta = self.modules_meta[module_id]
        forward = self.pp_stages_meta.get((stage_id, StageType.FORWARD))
        op_name = forward.op_name if forward is not None else pp_module_meta.op_name
        if op_name == LM_HEAD_TAG:
            for argument in kwargs_meta.leaves:
                if isinstance(argument, ModuleMeta) and argument.op_name in {
                    CROSS_ENTROPY_TAG,
                    MTP_LOSS_TAG,
                }:
                    op_name = argument.op_name
                    break
        if physical_resources is None:
            physical_resources = (
                forward.physical_resources
                if forward is not None
                else pp_module_meta.physical_resources
            )
        if pp_module_meta.op_name == "residual_add":
            assert not any(isinstance(arg, ModuleMeta) for arg in args_meta.leaves), (
                "Residual add should not have ModuleMeta"
            )
        self.pp_stages_meta[(stage_id, type)] = StageMeta(
            module_id=module_id,
            prefix=pp_module_meta.prefix,
            module_name=pp_module_meta.get_module_name(),
            op_name=op_name,
            inputs_meta_dict=inputs_meta_dict,
            outputs_meta_dict=outputs_meta_dict,
            args_meta=args_meta,
            kwargs_meta=kwargs_meta,
            physical_resource=physical_resources,
            fn=fn,
        )
        if move_to_first:
            self.pp_stages_meta.move_to_end((stage_id, type), last=False)

    def assign_to_storage(
        self, tensor: torch.Tensor, storage: torch.UntypedStorage
    ) -> None:
        tensor_meta = self.get_tensor_metadata(tensor)
        override_storage_id = self.tensor_id_generator.get_object_uid(storage)
        storage_id = tensor_meta.storage_id
        assert storage_id is not None
        if override_storage_id != storage_id:
            # assert len(self.storage_id_to_tensor_meta_id[storage_id]) <= 1, f"{tensor}, {tensor.shape}, {tensor.dtype}"
            id_list = self.storage_id_to_tensor_meta_id[storage_id]
            del self.storage_id_to_tensor_meta_id[storage_id]
            self.storage_id_to_tensor_meta_id[override_storage_id].extend(id_list)
            for tensor_id in id_list:
                tensor_meta = self.id_to_tensor_meta[tensor_id]
                tensor_meta.storage_id = override_storage_id
                tensor_meta.device = storage.device
            # tensor_meta.storage_id = override_storage_id
            # tensor_meta.device = storage.device

    def get_meta_objects_info(self) -> PPMetaObjectsInfo:
        for tensor_meta in self.id_to_tensor_meta.values():
            if tensor_meta.dynamic_group_name is not None:
                if tensor_meta.grad is not None:
                    assert (
                        tensor_meta.grad.dynamic_group_name
                        == tensor_meta.dynamic_group_name
                    )
        return PPMetaObjectsInfo(
            self.modules_meta,
            self.pp_stages_meta,
            self.storage_id_to_tensor_meta_id,
            self.id_to_tensor_meta,
            self.id_to_cpu_object_meta,
            parallelism=self.parallelism,
        )
