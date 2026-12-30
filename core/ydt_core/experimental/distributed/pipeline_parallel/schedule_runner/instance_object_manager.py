from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from torch.utils._pytree import tree_flatten

from ydt_core.experimental.distributed.pipeline_parallel.common import (
    SourceType,
    StageType,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.meta import (
    CollectionMeta,
    CPUObjectMeta,
    ModuleMeta,
    ObjectMeta,
    StageMeta,
    TensorMeta,
)
from ydt_core.experimental.distributed.pipeline_parallel.tensor_ops import (
    TensorOperations,
    TensorOperationsBuilder,
)

from .instance import (
    CollectionInstance,
    CPUObjectInstance,
    InstanceList,
    ModuleInstance,
    StorageInstance,
    TensorInstance,
)
from .stages import (
    FSDPBindings,
    StageInstance,
    StageOptimizer,
    StageYCCLRecv,
    StageYCCLSend,
    _FSDPStageInstanceBase,
    _ModelStageInstanceBase,
    _P2PStageInstanceBase,
    type_to_stage_cls,
)

if TYPE_CHECKING:
    from collections.abc import Callable, ItemsView, Sequence

    import torch
    from torch.distributed.device_mesh import DeviceMesh

    from ydt_core.distributed.parallel_dims import ParallelDims
    from ydt_core.distributed.yccl.p2p import YcclRecv, YcclSend
    from ydt_core.experimental.distributed.pipeline_parallel.fsdp import (
        PPFSDPOpProvider,
    )
    from ydt_core.experimental.distributed.pipeline_parallel.meta_run.meta_object_manager import (
        PPMetaObjectsInfo,
    )

OPTIMIZER_STAGE_KEY = ("__optimizer", StageType.OPTIMIZER_STEP, 0)


@dataclass(frozen=True)
class PPInstanceObjectsInfo:
    module_instances: dict[str, ModuleInstance]
    tensor_instances: dict[tuple[int, int], TensorInstance]
    storage_instances: dict[tuple[int, int], StorageInstance]
    stage_instances: dict[tuple[str, StageType, int], StageInstance]
    cpu_object_instances: dict[tuple[int, int], CPUObjectInstance]
    dynamic_group_instances: dict[tuple[str, int], list[TensorInstance]]

    def get_module_instance(self, module_id: str) -> ModuleInstance:
        assert module_id in self.module_instances, f"Unknown module_id: {module_id}"
        return self.module_instances[module_id]

    def module_instances_items(self) -> ItemsView[str, ModuleInstance]:
        return self.module_instances.items()


class InstanceObjectManager:
    def __init__(
        self,
        meta_object_info: PPMetaObjectsInfo,
        n_microbatches: int,
        *,
        tensor_operations: TensorOperations | None = None,
    ) -> None:
        self.tensor_operations = (
            tensor_operations
            if tensor_operations is not None
            else TensorOperationsBuilder().build()
        )
        self.n_microbatches = n_microbatches
        self.meta_object_info: PPMetaObjectsInfo = meta_object_info
        self.module_instances: dict[str, ModuleInstance] = {}
        self.storage_instances: dict[tuple[int, int], StorageInstance] = {}
        self.tensor_instances: dict[tuple[int, int], TensorInstance] = {}
        self.stage_instances: dict[tuple[str, StageType, int], StageInstance] = {}
        self.cpu_object_instances: dict[tuple[int, int], CPUObjectInstance] = {}
        self.dynamic_group_instances: dict[tuple[str, int], list[TensorInstance]] = (
            defaultdict(list)
        )

    def check_mbs_bounds(self, mbs: int) -> None:
        assert mbs >= 0, f"Negative mbs encountered: {mbs}"
        assert mbs < self.n_microbatches, (
            f"{mbs} out of bounds (n_microbatches={self.n_microbatches})"
        )

    def create_storage_instance(self, storage_id: int, mbs_id: int) -> StorageInstance:
        self.check_mbs_bounds(mbs_id)

        assert self.meta_object_info.id_in_storages_meta(storage_id), (
            f"unknown storage_id {storage_id}"
        )

        if (storage_id, mbs_id) in self.storage_instances:
            return self.storage_instances[(storage_id, mbs_id)]

        tensor_meta_ids = self.meta_object_info.get_tensor_ids_by_storage(storage_id)
        storage_instance = StorageInstance(
            storage_id, tensor_meta_ids, tensor_operations=self.tensor_operations
        )
        self.storage_instances[(storage_id, mbs_id)] = storage_instance
        return storage_instance

    def create_tensor_instance_from_meta(
        self, tensor_meta: TensorMeta, mbs_id: int
    ) -> TensorInstance:
        self.check_mbs_bounds(mbs_id)

        storage_id = tensor_meta.storage_id
        if storage_id is None:
            raise ValueError(f"Tensor metadata {tensor_meta.id} has no storage")

        if (tensor_meta.id, mbs_id) in self.tensor_instances:
            assert (storage_id, mbs_id) in self.storage_instances, (
                "Tensor Instance registered without storage"
            )
            return self.tensor_instances[(tensor_meta.id, mbs_id)]

        storage_instance = self.create_storage_instance(storage_id, mbs_id)

        tensor_instance = TensorInstance(tensor_meta, storage_instance)
        self.tensor_instances[(tensor_meta.id, mbs_id)] = tensor_instance
        return tensor_instance

    def create_tensor_instance_from_meta_with_grad(
        self, tensor_meta: TensorMeta, mbs_id: int
    ) -> TensorInstance:
        grad_meta = tensor_meta.grad
        tensor_instance = self.create_tensor_instance_from_meta(tensor_meta, mbs_id)
        if grad_meta is not None:
            tensor_instance.grad = self.create_tensor_instance_from_meta(
                grad_meta, mbs_id
            )
        return tensor_instance

    def store_tensor_instance(
        self, tensor_instance: TensorInstance, mbs_id: int
    ) -> None:
        self.check_mbs_bounds(mbs_id)
        storage_instance = tensor_instance.storage_instance
        self.tensor_instances[(tensor_instance.tensor_meta.id, mbs_id)] = (
            tensor_instance
        )
        self.storage_instances[(storage_instance.storage_id, mbs_id)] = storage_instance

    def create_module_instance_from_meta(
        self, module_meta: ModuleMeta, strict: bool = False
    ) -> ModuleInstance:
        module_id = module_meta.id
        if module_id in self.module_instances:
            return self.module_instances[module_id]
        if strict:
            raise ValueError(f"Module {module_id} should already exist")

        params_meta = list(module_meta.parameters_meta())
        assert all(
            self.meta_object_info.id_in_tensors_meta(p_m.id) for p_m in params_meta
        ), "Unknown parameters metadata encountered"

        param_instances = [
            self.create_tensor_instance_from_meta_with_grad(p_m, 0)
            for p_m in params_meta
        ]

        # Param instances must be identical for each mbs_id
        for mbs_id in range(1, self.n_microbatches):
            for param_instance in param_instances:
                self.store_tensor_instance(param_instance, mbs_id)
                grad_instance = param_instance.grad
                if grad_instance is not None:
                    self.store_tensor_instance(grad_instance, mbs_id)

        module_instance = ModuleInstance(module_meta, param_instances)
        self.module_instances[module_id] = module_instance

        return module_instance

    def create_cpu_object_instance_from_meta(
        self,
        cpu_object_meta: CPUObjectMeta,
        mbs_id: int,
        parallel_dims: ParallelDims | None = None,
    ) -> CPUObjectInstance:
        self.check_mbs_bounds(mbs_id)
        if (cpu_object_meta.id, mbs_id) in self.cpu_object_instances:
            return self.cpu_object_instances[(cpu_object_meta.id, mbs_id)]

        cpu_object_instance = CPUObjectInstance(cpu_object_meta, parallel_dims)
        self.cpu_object_instances[(cpu_object_meta.id, mbs_id)] = cpu_object_instance
        return cpu_object_instance

    def instantiate_meta_object(
        self, meta: ObjectMeta, mbs_id: int
    ) -> TensorInstance | ModuleInstance | CPUObjectInstance:
        if isinstance(meta, TensorMeta):
            return self.create_tensor_instance_from_meta_with_grad(meta, mbs_id)
        elif isinstance(meta, ModuleMeta):
            return self.create_module_instance_from_meta(meta, strict=True)
        elif isinstance(meta, CPUObjectMeta):
            return self.create_cpu_object_instance_from_meta(meta, mbs_id)
        raise TypeError(f"Unsupported meta type: {type(meta)}")

    def instantiate_collection_meta(
        self, collection_meta: Any, mbs_id: int
    ) -> CollectionInstance:
        """Instantiate a :class:`CollectionMeta` into a :class:`CollectionInstance`.

        Each leaf ``*Meta`` becomes its Instance; the pytree ``spec`` is carried
        through unchanged for ``tree_unflatten`` at retrieve time. A bare ``[]`` /
        ``{}`` fallback (a stage with no recorded meta) yields an empty instance.
        """
        if isinstance(collection_meta, CollectionMeta):
            leaves = [
                self.instantiate_meta_object(meta, mbs_id)
                for meta in collection_meta.leaves
            ]
            return CollectionInstance(leaves, collection_meta.spec)
        _, spec = tree_flatten(collection_meta)
        return CollectionInstance([], spec)

    def instantiate_meta_collection(self, collection: Any, mbs_id: int) -> Any:
        """Recursively instantiate all meta objects inside any collection.

        Handles lists, tuples, dicts, and nested structures, as well as bare
        ObjectMeta leaves. The collection structure is preserved.
        """
        if isinstance(collection, ObjectMeta):
            return self.instantiate_meta_object(collection, mbs_id)
        if isinstance(collection, (list, tuple)):
            return type(collection)(
                self.instantiate_meta_collection(item, mbs_id) for item in collection
            )
        if isinstance(collection, dict):
            return {
                k: self.instantiate_meta_collection(v, mbs_id)
                for k, v in collection.items()
            }
        return collection

    def instantiate_source_dict(
        self,
        metas: dict[SourceType, list[TensorMeta | CPUObjectMeta | ModuleMeta]],
        mbs_id: int,
    ) -> dict[SourceType, InstanceList]:
        return {
            source: [self.instantiate_meta_object(meta, mbs_id) for meta in values]
            for source, values in metas.items()
        }

    def instantiate_tensor_source_dict(
        self,
        metas: dict[SourceType, list[TensorMeta | CPUObjectMeta | ModuleMeta]],
        mbs_id: int,
    ) -> dict[SourceType, list[TensorInstance]]:
        result: dict[SourceType, list[TensorInstance]] = {}
        for source, values in metas.items():
            instances = []
            for meta in values:
                if not isinstance(meta, TensorMeta):
                    raise TypeError(
                        f"Communication stage requires tensor metadata, got {type(meta)}"
                    )
                instances.append(
                    self.create_tensor_instance_from_meta_with_grad(meta, mbs_id)
                )
            result[source] = instances
        return result

    def create_optimizer_stage_instance(
        self,
        streams: Sequence[torch.cuda.Stream],
        pp_mesh: DeviceMesh | None,
    ) -> StageOptimizer:
        if OPTIMIZER_STAGE_KEY in self.stage_instances:
            existing = self.stage_instances[OPTIMIZER_STAGE_KEY]
            assert isinstance(existing, StageOptimizer)
            return existing

        stage = StageOptimizer(
            input_dict={
                SourceType.PARAM: [
                    instance
                    for module in self.module_instances.values()
                    for instance in module.param_instances
                ]
            },
            streams=streams,
            pp_mesh=pp_mesh,
        )
        self.stage_instances[OPTIMIZER_STAGE_KEY] = stage
        return stage

    def create_stage_instance(
        self,
        stage_meta: StageMeta,
        stage_id: str,
        type: StageType,
        mbs_id: int,
        inputs_meta_dict: dict[
            SourceType, list[TensorMeta | CPUObjectMeta | ModuleMeta]
        ],
        outputs_meta_dict: dict[
            SourceType, list[TensorMeta | CPUObjectMeta | ModuleMeta]
        ],
        args_meta: CollectionMeta,
        kwargs_meta: CollectionMeta,
        fn: Callable[..., Any] | None,
        stream: torch.cuda.Stream | tuple[torch.cuda.Stream, ...],
    ) -> _ModelStageInstanceBase:
        if (stage_id, type, mbs_id) in self.stage_instances:
            existing = self.stage_instances[(stage_id, type, mbs_id)]
            assert isinstance(existing, _ModelStageInstanceBase)
            return existing

        stage_cls = type_to_stage_cls[type]
        assert issubclass(stage_cls, _ModelStageInstanceBase)
        inputs_instance_dict = self.instantiate_source_dict(inputs_meta_dict, mbs_id)
        outputs_instance_dict = self.instantiate_source_dict(outputs_meta_dict, mbs_id)
        args_instances = self.instantiate_collection_meta(args_meta, mbs_id)
        kwargs_instances = self.instantiate_collection_meta(kwargs_meta, mbs_id)

        stage = stage_cls(
            stage_meta,
            stage_id,
            mbs_id,
            inputs_instance_dict,
            outputs_instance_dict,
            args_instances,
            kwargs_instances,
            fn,
            stream,
            tensor_operations=self.tensor_operations,
        )

        self.stage_instances[(stage_id, type, mbs_id)] = stage
        return stage

    def create_fsdp_stage_instance(
        self,
        module_id: str,
        type: StageType,
        mbs_id: int,
        inputs_meta_dict: dict[
            SourceType, list[TensorMeta | CPUObjectMeta | ModuleMeta]
        ],
        outputs_meta_dict: dict[
            SourceType, list[TensorMeta | CPUObjectMeta | ModuleMeta]
        ],
        module_instances: list[ModuleInstance],
        stream: torch.cuda.Stream | tuple[torch.cuda.Stream, ...],
        *,
        fsdp_provider: PPFSDPOpProvider | None = None,
        fsdp_bindings: FSDPBindings | None = None,
    ) -> _FSDPStageInstanceBase:
        if (module_id, type, mbs_id) in self.stage_instances:
            existing = self.stage_instances[(module_id, type, mbs_id)]
            assert isinstance(existing, _FSDPStageInstanceBase)
            return existing

        stage_cls = type_to_stage_cls[type]
        assert issubclass(stage_cls, _FSDPStageInstanceBase)
        inputs_instance_dict = self.instantiate_tensor_source_dict(
            inputs_meta_dict, mbs_id
        )
        outputs_instance_dict = self.instantiate_tensor_source_dict(
            outputs_meta_dict, mbs_id
        )
        stage = stage_cls(
            module_id,
            mbs_id,
            inputs_instance_dict,
            outputs_instance_dict,
            module_instances,
            stream,
            fsdp_provider=fsdp_provider,
            fsdp_bindings=fsdp_bindings,
        )
        self.stage_instances[(module_id, type, mbs_id)] = stage
        return stage

    def create_p2p_stage_instance(
        self,
        module_id: str,
        type: StageType,
        mbs_id: int,
        inputs_meta_dict: dict[
            SourceType, list[TensorMeta | CPUObjectMeta | ModuleMeta]
        ],
        outputs_meta_dict: dict[
            SourceType, list[TensorMeta | CPUObjectMeta | ModuleMeta]
        ],
        fn: Callable[..., Any] | None,
        stream: torch.cuda.Stream | tuple[torch.cuda.Stream, ...],
        *,
        peer_rank: int = 0,
        group: torch.distributed.ProcessGroup | None = None,
        meta_group: torch.distributed.ProcessGroup | None = None,
        yccl_send: YcclSend | None = None,
        yccl_recv: YcclRecv | None = None,
    ) -> _P2PStageInstanceBase:
        if (module_id, type, mbs_id) in self.stage_instances:
            existing = self.stage_instances[(module_id, type, mbs_id)]
            assert isinstance(existing, _P2PStageInstanceBase)
            return existing

        stage_cls = type_to_stage_cls[type]
        assert issubclass(stage_cls, _P2PStageInstanceBase)
        inputs_instance_dict = self.instantiate_tensor_source_dict(
            inputs_meta_dict, mbs_id
        )
        outputs_instance_dict = self.instantiate_tensor_source_dict(
            outputs_meta_dict, mbs_id
        )
        stage = stage_cls(
            module_id,
            mbs_id,
            inputs_instance_dict,
            outputs_instance_dict,
            fn,
            stream,
            peer_rank=peer_rank,
            group=group,
            meta_group=meta_group,
        )
        if isinstance(stage, StageYCCLSend):
            stage.yccl_send = yccl_send
        if isinstance(stage, StageYCCLRecv):
            stage.yccl_recv = yccl_recv
        self.stage_instances[(module_id, type, mbs_id)] = stage
        return stage

    def get_instance_objects_info(self) -> PPInstanceObjectsInfo:
        return PPInstanceObjectsInfo(
            self.module_instances,
            self.tensor_instances,
            self.storage_instances,
            self.stage_instances,
            self.cpu_object_instances,
            self.dynamic_group_instances,
        )
