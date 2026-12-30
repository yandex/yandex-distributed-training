from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor
from torch.nested._internal.nested_tensor import NestedTensor

from ydt_core.experimental.distributed.pipeline_parallel.resources import (
    ResourceAssignment,
    ResourceInput,
    collective_resources,
    mesh_topology,
)
from ydt_core.fp8.tensor import FP8BlockwiseTensor

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    import torch
    from torch.utils._pytree import TreeSpec

    from ydt_core.experimental.distributed.pipeline_parallel.common import (
        SourceType,
        StageType,
    )
    from ydt_core.experimental.distributed.pipeline_parallel.meta_run.profiling.types import (
        AllocationRecord,
        StageStatistics,
    )

type MetaList = list[TensorMeta | ModuleMeta | CPUObjectMeta]
type MetaDict = dict[str, TensorMeta | ModuleMeta | CPUObjectMeta]


class ObjectMeta:
    def __init__(self) -> None:
        self.consumer_stages: list[tuple[str, StageType]] = []
        self.producer_stage: tuple[str, StageType] | None = None
        self.var_names: list[str] = []

    def add_consumer_stage(self, graph_stage: tuple[str, StageType]) -> None:
        if graph_stage not in self.consumer_stages:
            self.consumer_stages.append(graph_stage)

    def add_producer_stage(self, graph_stage: tuple[str, StageType]) -> None:
        if self.producer_stage is None:
            self.producer_stage = graph_stage
        # else:
        #     raise ValueError("Producer stage already exists")

    def bind_var_name(self, var_name: str) -> None:
        if var_name not in self.var_names:
            self.var_names.append(var_name)


class TensorMeta(ObjectMeta):
    def __init__(
        self,
        tensor: torch.Tensor,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        *,
        id: int,
        storage_id: int | None = None,
        source: SourceType | None = None,
        dynamic_group_name: str | None = None,
    ) -> None:
        super().__init__()
        self.id = id
        self.is_floating_point = tensor.is_floating_point()
        self.storage_id = storage_id
        self.dtype = tensor.dtype if dtype is None else dtype
        self.device = device if device is not None else tensor.device
        self.consumer_stages: list[tuple[str, StageType]] = []
        self.source = source
        self.is_input = False
        self.grad: TensorMeta | None = None
        self.scale_shape: torch.Size | None = None
        self.offsets: torch.Tensor | None = None
        self.dynamic_group_name = dynamic_group_name
        self.owner_module_id: str | None = None
        if tensor.is_nested:
            self._init_nested_tensor(tensor)
        elif isinstance(tensor, DTensor):
            local_tensor = tensor._local_tensor
            if local_tensor.is_nested:
                self._init_nested_tensor(local_tensor)
            elif isinstance(local_tensor, FP8BlockwiseTensor):
                self._init_fp8_tensor(local_tensor)
            else:
                self._init_default_tensor(local_tensor)
            self.virtual_shape = tensor.shape
            self.is_dtensor = True
        elif isinstance(tensor, FP8BlockwiseTensor):
            self._init_fp8_tensor(tensor)
        else:
            self._init_default_tensor(tensor)

    def _init_nested_tensor(self, tensor: torch.Tensor) -> None:
        if not isinstance(tensor, NestedTensor):
            raise TypeError("PP metadata requires jagged NestedTensor inputs")
        values = cast("Callable[[], torch.Tensor]", tensor.values)()
        self.shape = values.shape
        self.virtual_shape = tensor.shape
        self.numel = values.numel()
        self.offsets = cast("Callable[[], torch.Tensor]", tensor.offsets)()
        self.is_nested = True
        self.is_dtensor = False
        self.is_fp8 = False

    def _init_dtensor(self, tensor: DTensor) -> None:
        self.shape = tensor._local_tensor.shape
        self.virtual_shape = tensor.shape
        self.numel = tensor._local_tensor.numel()
        self.is_nested = False
        self.is_dtensor = True
        self.is_fp8 = False
        self.offsets = None

    def _init_fp8_tensor(self, tensor: FP8BlockwiseTensor) -> None:
        self.shape = tensor.shape
        self.virtual_shape = tensor.shape
        self.numel = tensor.numel()
        self.is_nested = False
        self.is_dtensor = False
        self.is_fp8 = True
        self.offsets = None
        self.dtype = tensor._data.dtype
        self.scale_shape = tensor._scale.shape

    def _init_default_tensor(self, tensor: torch.Tensor) -> None:
        self.shape = tensor.shape
        self.virtual_shape = tensor.shape
        self.numel = tensor.numel()
        self.is_nested = False
        self.is_dtensor = False
        self.is_fp8 = False
        self.offsets = None


class ModuleMeta(ObjectMeta, ResourceAssignment):
    def __init__(
        self,
        module: type[torch.nn.Module],
        args: Sequence[Any],
        kwargs: dict[str, Any],
        physical_resource: ResourceInput,
        id: str,
        prefix: str = "",
        *,
        module_kind: str = "nn_module",
        op_name: str | None = None,
        enable_gradw: bool = False,
    ) -> None:
        super().__init__()
        self.module = module
        self.args = args
        self.kwargs = kwargs
        self.id = id
        self.prefix = prefix
        self.params_meta: list[TensorMeta] = []
        self.physical_resource = physical_resource
        self.module_kind = module_kind
        self.op_name = op_name if op_name is not None else self.module.__name__
        self.enable_gradw = enable_gradw

    def instantiate(self) -> torch.nn.Module:
        return self.module(*self.args, **self.kwargs)

    def get_module_name(self) -> str:
        return self.module.__name__

    def register_param(self, weight_meta: TensorMeta) -> None:
        if weight_meta in self.params_meta:
            return
        self.params_meta.append(weight_meta)

    def parameters_meta(self) -> Iterator[TensorMeta]:
        yield from self.params_meta


class _MeshPlaceholder:
    def __init__(self, mesh: DeviceMesh, local_world_size: int | None = None) -> None:
        self.mesh_dim_name = mesh.mesh_dim_names[0] if mesh.mesh_dim_names else None
        self.shape: tuple[int, ...] | None = mesh.shape
        topology = mesh_topology(mesh, local_world_size)
        self.local_world_size = local_world_size
        self.intra_size = topology.intra_size if topology is not None else None
        self.inter_size = topology.inter_size if topology is not None else None
        self.physical_resources = list(collective_resources(topology))

    def __repr__(self) -> str:
        return f"DeviceMeshPlaceholder(shape={self.shape}, mesh_dim_name={self.mesh_dim_name}, physical_resources={self.physical_resources})"


class CPUObjectMeta(ObjectMeta):
    """Metadata for objects that are not on GPU.

    Essentially, it should wrap anything that is not a PyTorch tensor or a PyTorch module.
    This is used to track the metadata of objects that are not on GPU, but are still part of the pipeline parallelism.
    """

    def __init__(
        self,
        object: Any,
        id: int,
        cls: type | None,
        args: list[Any] | None = None,
        kwargs: dict[str, Any] | None = None,
        object_tag: str | None = None,
        local_world_size: int | None = None,
    ) -> None:
        super().__init__()
        self.object = object
        self.cls = cls
        self.id = id
        self.args = args or []
        self.kwargs = kwargs or {}
        self.object_tag = object_tag
        self.is_input = False
        # special case for objects that are or contain DeviceMesh objects
        self.inject_mesh_placeholders(local_world_size)

    def inject_mesh_placeholders(self, local_world_size: int | None = None) -> None:
        # injcet MeshPlaceHolder object inplace into args, kwargs and object
        for i, arg in enumerate(self.args):
            if isinstance(arg, DeviceMesh):
                self.args[i] = _MeshPlaceholder(arg, local_world_size)
        for key, value in self.kwargs.items():
            if isinstance(value, DeviceMesh):
                self.kwargs[key] = _MeshPlaceholder(value, local_world_size)
        if isinstance(self.object, DeviceMesh):
            self.object = _MeshPlaceholder(self.object, local_world_size)


class CollectionMeta:
    """Flattened args/kwargs: pytree leaves (as ``*Meta``) + reconstruction spec.

    ``leaves`` are ``TensorMeta`` / ``CPUObjectMeta`` / ``ModuleMeta`` in pytree
    leaf order; ``spec`` is the ``torch.utils._pytree`` ``TreeSpec`` that rebuilds
    the original nested structure (lists / tuples / dicts / registered
    dataclasses). At runtime the mirror :class:`CollectionInstance` holds one
    Instance per leaf and reconstructs the real structure via ``tree_unflatten``.
    """

    def __init__(self, leaves: MetaList, spec: TreeSpec) -> None:
        self.leaves = leaves
        self.spec = spec

    def iter_leaves(self) -> Iterator[TensorMeta | ModuleMeta | CPUObjectMeta]:
        """Iterate over the flattened metadata leaves in pytree order."""
        yield from self.leaves


class FuncMeta(ObjectMeta):
    def __init__(
        self,
        func: Callable[..., Any],
        id: int,
        args_meta: MetaList,
        kwargs_meta: MetaDict,
    ) -> None:
        super().__init__()
        self.func = func
        self.id = id
        self.args_meta = args_meta
        self.kwargs_meta = kwargs_meta


class StageMeta(ResourceAssignment):
    def __init__(
        self,
        module_id: str,
        prefix: str,
        module_name: str,
        op_name: str,
        inputs_meta_dict: Mapping[
            SourceType, Sequence[TensorMeta | ModuleMeta | CPUObjectMeta]
        ],
        outputs_meta_dict: Mapping[
            SourceType, Sequence[TensorMeta | ModuleMeta | CPUObjectMeta]
        ],
        args_meta: CollectionMeta,
        kwargs_meta: CollectionMeta,
        physical_resource: ResourceInput = None,
        fn: Callable[..., Any] | None = None,
    ) -> None:
        # The module instance that owns this stage's parameters. The stage
        # is keyed in ``pp_stages_meta`` by a per-call ``stage_id``; the
        # same ``module_id`` can appear on multiple stages when one module
        # is invoked from several call sites.
        self.module_id = module_id
        self.prefix = prefix
        self.module_name = module_name
        self.op_name = op_name
        self.fn = fn
        self.inputs_meta_dict: dict[SourceType, MetaList] = {
            source: list(metas) for source, metas in inputs_meta_dict.items()
        }
        self.outputs_meta_dict: dict[SourceType, MetaList] = {
            source: list(metas) for source, metas in outputs_meta_dict.items()
        }
        self.args_meta = args_meta
        self.kwargs_meta = kwargs_meta
        self.physical_resource = physical_resource
        # Set to True by backward registration of the corresponding forward stage
        # when this stage's outputs feed into autograd.
        self.stage_requires_grad: bool = False
        # Populated after profiling.
        self.stage_statistics: StageStatistics | None = None
        self.allocation_records: list[AllocationRecord] = []

    def get_inputs_meta(self, source: SourceType) -> MetaList:
        assert source in self.inputs_meta_dict, (
            f"Source {source} not found in inputs_meta_dict"
        )
        return self.inputs_meta_dict[source]

    def get_outputs_meta(self, source: SourceType) -> MetaList:
        assert source in self.outputs_meta_dict, (
            f"Source {source} not found in outputs_meta_dict"
        )
        return self.outputs_meta_dict[source]

    def set_outputs_meta(
        self,
        source: SourceType,
        outputs_meta: Sequence[TensorMeta | ModuleMeta | CPUObjectMeta],
    ) -> None:
        self.outputs_meta_dict.setdefault(source, []).extend(outputs_meta)

    def set_inputs_meta(
        self,
        source: SourceType,
        inputs_meta: Sequence[TensorMeta | ModuleMeta | CPUObjectMeta],
    ) -> None:
        self.inputs_meta_dict.setdefault(source, []).extend(inputs_meta)

    def get_output_tensors_meta(self, source: SourceType) -> list[TensorMeta]:
        return [
            meta
            for meta in self.get_outputs_meta(source)
            if isinstance(meta, TensorMeta)
        ]

    def get_input_tensors_meta(self, source: SourceType) -> list[TensorMeta]:
        return [
            meta
            for meta in self.get_inputs_meta(source)
            if isinstance(meta, TensorMeta)
        ]
