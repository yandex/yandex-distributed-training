"""Serialization / deserialization for :class:`PPMetaObjectsInfo`.

Design
------
Output format: **structured JSON** (human-readable).

* Primitive fields (int, float, str, bool, None) are stored directly.
* ``torch.dtype``  →  string name, e.g. ``"float32"``, ``"bfloat16"``
* ``torch.device`` →  string, e.g. ``"meta"``, ``"cuda:0"``
* Enum values  →  string name, e.g. ``"FORWARD"``, ``"FWD_OUTPUT"``
* Callables / class objects →  ``{"__fqn__": "fully.qualified.Name"}``

  Reconstructed by re-importing the FQN.  Lambdas and locally-defined
  functions raise on encode — they have no stable importable name.

* Arbitrary Python objects (``ModuleMeta.args/kwargs``, ``CPUObjectMeta``
  args / object) →  ``{"__pickle__": "<base64>"}`` using stdlib ``pickle``.
* Cross-object references within meta collections:
  ``{"$ref": "tensor|module|cpu|func", "id": <id>}``

Object identity (TensorMeta appearing in multiple StageMeta inputs/outputs,
params_meta, etc.) is preserved through a **flat-by-ID layout**::

    {
      "format_version": "6",
      "tensors"    : { "<id>": TensorMetaJSON, … },
      "modules"    : { "<id>": ModuleMetaJSON, … },
      "stages"     : { "<stage_id>|<StageType.name>": StageMetaJSON, … },
      "cpu_objects": { "<id>": CPUObjectMetaJSON, … },
      "func_metas" : { "<id>": FuncMetaJSON, … },
      "storage_map": { "<storage_id>": [tensor_id1, …], … }
    }

``TensorMeta.grad`` links are resolved in a second pass after all tensors
have been reconstructed.

Public API
----------
* :func:`save`        -  ``PPMetaObjectsInfo`` → JSON file
* :func:`load`        -  JSON file → ``PPMetaObjectsInfo``
* :func:`serialize`   -  ``PPMetaObjectsInfo`` → JSON-serialisable ``dict``
* :func:`deserialize` -  ``dict`` → ``PPMetaObjectsInfo``
"""

from __future__ import annotations

import base64
import importlib
import json
import pickle
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

import torch
from torch.utils._pytree import treespec_dumps, treespec_loads

from ydt_core.experimental.distributed.pipeline_parallel.common import (
    SourceType,
    StageType,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.meta import (
    CollectionMeta,
    CPUObjectMeta,
    FuncMeta,
    MetaList,
    ModuleMeta,
    StageMeta,
    TensorMeta,
    _MeshPlaceholder,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.meta_object_manager import (
    PPMetaObjectsInfo,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.profiling.types import (
    AllocationRecord,
    Metric,
    StageStatistics,
)
from ydt_core.experimental.distributed.pipeline_parallel.resources import (
    NETWORK_RESOURCES,
    migrate_resources,
)

FORMAT_VERSION = "6"

_DTYPE_TO_STR: dict[torch.dtype, str] = {
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float64: "float64",
    torch.int64: "int64",
    torch.int32: "int32",
    torch.int16: "int16",
    torch.int8: "int8",
    torch.uint8: "uint8",
    torch.bool: "bool",
    torch.float8_e4m3fn: "float8_e4m3fn",
    torch.float8_e5m2: "float8_e5m2",
}
_STR_TO_DTYPE: dict[str, torch.dtype] = {v: k for k, v in _DTYPE_TO_STR.items()}


# ---------------------------------------------------------------------------
# pickle helpers
# ---------------------------------------------------------------------------


def _pickle_encode(obj: Any) -> str:
    return base64.b64encode(pickle.dumps(obj)).decode("ascii")


def _pickle_decode(s: str) -> Any:
    return pickle.loads(base64.b64decode(s.encode("ascii")))


# ---------------------------------------------------------------------------
# callable helpers  (class objects, functions, bound/unbound methods)
# ---------------------------------------------------------------------------


_LEGACY_PP_FQN_PREFIX = "ydt_core.distributed.pp."
_NEW_PP_FQN_PREFIX = "ydt_core.experimental.distributed.pipeline_parallel."


def _import_fqn(fqn: str) -> Any:
    """Import an object by its fully qualified name.

    Tries progressively shorter module paths to handle nested classes
    (e.g. ``"pkg.module.Outer.Inner"``).
    """
    if fqn.startswith(_LEGACY_PP_FQN_PREFIX):
        fqn = _NEW_PP_FQN_PREFIX + fqn.removeprefix(_LEGACY_PP_FQN_PREFIX)
    # NoneType is not exposed as builtins.NoneType but is importable via type(None).
    if fqn == "builtins.NoneType":
        return type(None)
    parts = fqn.split(".")
    for i in range(len(parts), 0, -1):
        try:
            mod = importlib.import_module(".".join(parts[:i]))
            obj: Any = mod
            for attr in parts[i:]:
                obj = getattr(obj, attr)
            return obj
        except (ImportError, AttributeError):
            continue
    raise ImportError(f"Cannot import {fqn!r}")


def _encode_callable(obj: Any) -> dict[str, str] | None:
    """Encode a callable or class by its fully-qualified import path.

    For module-level classes and methods (after ``@pp_module_factory``
    decoration) the FQN resolves to the PP wrapper, which in ``RUN`` mode
    transparently calls the original fn.

    Raises ``ValueError`` for objects without a stable FQN (lambdas,
    locally-defined functions, closures) — those have no portable way to be
    re-imported and should not appear in serialised meta.
    """
    if obj is None:
        return None
    try:
        return {"__fqn__": f"{obj.__module__}.{obj.__qualname__}"}
    except AttributeError as e:
        raise ValueError(
            f"Cannot serialize callable {obj!r}: missing __module__ or "
            "__qualname__. Lambdas / locally-defined functions are not "
            "supported."
        ) from e


def _decode_callable(data: dict[str, str] | None) -> Any:
    if data is None:
        return None
    if "__fqn__" not in data:
        raise ValueError(f"Cannot decode callable without __fqn__: {data}")
    return _import_fqn(data["__fqn__"])


# ---------------------------------------------------------------------------
# primitive / arbitrary-value helpers
# ---------------------------------------------------------------------------


def _encode_dtype(dtype: torch.dtype) -> str:
    return _DTYPE_TO_STR.get(dtype, str(dtype))


def _decode_dtype(s: str) -> torch.dtype:
    if s in _STR_TO_DTYPE:
        return _STR_TO_DTYPE[s]
    # last-resort: e.g. "torch.float32" produced by str()
    name = s.removeprefix("torch.")
    dtype = getattr(torch, name, None)
    if isinstance(dtype, torch.dtype):
        return dtype
    raise ValueError(f"Unknown dtype string: {s!r}")


# ---------------------------------------------------------------------------
# CPUObjectMeta-specific value helpers
# ---------------------------------------------------------------------------

_BUILTIN_TYPES = (type(None), bool, int, float, str)


def _encode_mesh_placeholder(mp: _MeshPlaceholder) -> dict[str, Any]:
    return {
        "__mesh_placeholder__": {
            "mesh_dim_name": mp.mesh_dim_name,
            "physical_resources": list(mp.physical_resources),
            "local_world_size": getattr(mp, "local_world_size", None),
            "intra_size": getattr(mp, "intra_size", None),
            "inter_size": getattr(mp, "inter_size", None),
            "shape": list(mp.shape) if mp.shape is not None else None,
        }
    }


def _decode_mesh_placeholder(data: dict[str, Any]) -> _MeshPlaceholder:
    mp: _MeshPlaceholder = object.__new__(_MeshPlaceholder)
    mp.mesh_dim_name = data["mesh_dim_name"]
    mp.physical_resources = list(
        migrate_resources(data.get("physical_resources") or NETWORK_RESOURCES)
    )
    mp.local_world_size = data.get("local_world_size")
    mp.intra_size = data.get("intra_size")
    mp.inter_size = data.get("inter_size")
    mp.shape = torch.Size(data["shape"]) if data.get("shape") is not None else None
    return mp


def _encode_cpu_object_value(obj: Any) -> Any:
    """Serialize CPUObjectMeta.object.

    Only Python builtins and _MeshPlaceholder are stored.  Everything else
    (rank-specific objects, Work handles, etc.) is stored as ``null`` — the
    real value will be injected at runtime via ``CPUObjectInstance.store()``
    or the builder's ``_link_cpu_objects`` step.
    """
    if isinstance(obj, _BUILTIN_TYPES):
        return obj
    if isinstance(obj, _MeshPlaceholder):
        return _encode_mesh_placeholder(obj)
    return None


def _decode_cpu_object_value(data: Any) -> Any:
    if data is None:
        return None
    if isinstance(data, dict) and "__mesh_placeholder__" in data:
        return _decode_mesh_placeholder(data["__mesh_placeholder__"])
    return data  # Python builtin stored as-is


def _encode_cpu_arg(arg: Any) -> Any:
    """Serialize one element of CPUObjectMeta.args or .kwargs.

    Builtins and _MeshPlaceholder are handled directly.  Other objects are
    attempted via pickle (e.g. EPConfig, MoEMLPConfig); if pickle fails the
    slot is stored as ``null`` and must be injected at runtime.
    """
    if isinstance(arg, _BUILTIN_TYPES):
        return arg
    if isinstance(arg, _MeshPlaceholder):
        return _encode_mesh_placeholder(arg)
    try:
        return {"__pickle__": _pickle_encode(arg)}
    except Exception:
        return None


def _decode_cpu_arg(data: Any) -> Any:
    if data is None:
        return None
    if isinstance(data, dict):
        if "__mesh_placeholder__" in data:
            return _decode_mesh_placeholder(data["__mesh_placeholder__"])
        if "__pickle__" in data:
            try:
                return _pickle_decode(data["__pickle__"])
            except Exception:
                return None
    return data  # Python builtin


# ---------------------------------------------------------------------------
# meta-reference helpers  (cross-references between ObjectMeta instances)
# ---------------------------------------------------------------------------

_Registries = dict[
    str, Mapping[Any, TensorMeta | ModuleMeta | CPUObjectMeta | FuncMeta]
]  # kind → {id → ObjectMeta}


def _encode_meta_ref(meta: Any) -> dict[str, Any]:
    """Encode a reference to a known ObjectMeta by kind + id."""
    if isinstance(meta, TensorMeta):
        return {"$ref": "tensor", "id": meta.id}
    if isinstance(meta, ModuleMeta):
        return {"$ref": "module", "id": meta.id}
    if isinstance(meta, CPUObjectMeta):
        return {"$ref": "cpu", "id": meta.id}
    if isinstance(meta, FuncMeta):
        return {"$ref": "func", "id": meta.id}
    # Fallback for unexpected types inside meta collections
    return {"__pickle__": _pickle_encode(meta)}


def _encode_meta_list(items: list[Any]) -> list[dict[str, Any]]:
    return [_encode_meta_ref(m) for m in items]


def _encode_meta_dict(items: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {k: _encode_meta_ref(v) for k, v in items.items()}


def _decode_meta_item(data: Any, regs: _Registries) -> Any:
    if isinstance(data, dict):
        if "$ref" in data:
            return regs[data["$ref"]][data["id"]]
        if "__pickle__" in data:
            return _pickle_decode(data["__pickle__"])
    return data


def _decode_meta_list(items: list[Any], regs: _Registries) -> list[Any]:
    return [_decode_meta_item(x, regs) for x in items]


def _decode_meta_dict(items: dict[str, Any], regs: _Registries) -> dict[str, Any]:
    return {k: _decode_meta_item(v, regs) for k, v in items.items()}


# ---------------------------------------------------------------------------
# CollectionMeta  (flattened args/kwargs: leaf metas + pytree spec)
# ---------------------------------------------------------------------------


def _serialize_collection_meta(cm: CollectionMeta) -> dict[str, Any]:
    """Leaves as meta $refs; spec via pytree ``treespec_dumps`` (JSON string).

    Any custom pytree node type in the spec (e.g. a ``register_dataclass``'d
    dataclass) must have been registered with a ``serialized_type_name`` or
    ``treespec_dumps`` will raise.
    """
    return {
        "leaves": _encode_meta_list(cm.leaves),
        "spec": treespec_dumps(cm.spec),
    }


def _deserialize_collection_meta(
    data: dict[str, Any], regs: _Registries
) -> CollectionMeta:
    return CollectionMeta(
        _decode_meta_list(data["leaves"], regs),
        treespec_loads(data["spec"]),
    )


# ---------------------------------------------------------------------------
# TensorMeta
# ---------------------------------------------------------------------------


def _try_serialize_shape(shape: Sequence[int]) -> list[int] | None:
    """Serialize a torch.Size to a list of plain ints.

    Returns ``None`` if any dimension is symbolic (e.g. NestedIntNode for
    nested tensors), allowing the caller to fall back to a safe default.
    """
    try:
        return [int(d) for d in shape]
    except (AttributeError, TypeError, RuntimeError):
        return None


def _serialize_tensor_meta(tm: TensorMeta) -> dict[str, Any]:
    producer_stage = (
        _stage_key(*tm.producer_stage) if tm.producer_stage is not None else None
    )
    if tm.source is None:
        raise ValueError("Cannot serialize tensor metadata without a source")
    return {
        "id": tm.id,
        "shape": _try_serialize_shape(tm.shape) or [],
        "numel": tm.numel,
        "dtype": _encode_dtype(tm.dtype),
        "device": str(tm.device),
        "storage_id": tm.storage_id,
        "is_nested": tm.is_nested,
        "is_dtensor": getattr(tm, "is_dtensor", False),
        "is_fp8": getattr(tm, "is_fp8", False),
        # virtual_shape may contain NestedIntNode for nested tensors - skip those
        "virtual_shape": _try_serialize_shape(getattr(tm, "virtual_shape", tm.shape)),
        "is_floating_point": tm.is_floating_point,
        "source": tm.source.name,
        "consumer_stages": [_stage_key(mid, st) for mid, st in tm.consumer_stages],
        # grad is a reference to another TensorMeta - store id only
        "grad_id": tm.grad.id if tm.grad is not None else None,
        # offsets only present for nested tensors
        "offsets": tm.offsets.tolist() if tm.offsets is not None else None,
        # scale_shape only present for FP8 tensors
        "scale_shape": (
            _try_serialize_shape(tm.scale_shape) if tm.scale_shape is not None else None
        ),
        "producer_stage": producer_stage,
        "var_names": list(getattr(tm, "var_names", [])),
        "is_input": tm.is_input,
        "dynamic_group_name": tm.dynamic_group_name,
    }


def _deserialize_tensor_meta_pass1(data: dict[str, Any]) -> TensorMeta:
    """Reconstruct TensorMeta attributes without resolving the grad link."""
    tm: TensorMeta = object.__new__(TensorMeta)
    tm.id = data["id"]
    tm.shape = torch.Size(data["shape"])
    tm.numel = data["numel"]
    tm.dtype = _decode_dtype(data["dtype"])
    tm.device = torch.device(data["device"])
    tm.storage_id = data["storage_id"]
    tm.is_nested = data["is_nested"]
    tm.is_dtensor = data.get("is_dtensor", False)
    tm.is_fp8 = data.get("is_fp8", False)
    scale_shape = data.get("scale_shape")
    tm.scale_shape = torch.Size(scale_shape) if scale_shape is not None else None
    vs_data = data.get("virtual_shape")
    tm.virtual_shape = torch.Size(vs_data) if vs_data is not None else tm.shape
    tm.is_floating_point = data["is_floating_point"]
    tm.source = SourceType[data["source"]]
    tm.grad = None  # resolved in pass 2
    tm.consumer_stages = [
        _parse_stage_key(stage_key) for stage_key in data["consumer_stages"]
    ]
    tm.producer_stage = (
        _parse_stage_key(data["producer_stage"])
        if data["producer_stage"] is not None
        else None
    )
    tm.is_input = data["is_input"]
    tm.dynamic_group_name = data["dynamic_group_name"]
    # backward-compat: v1 had "var_name" (str|None); v2 uses "var_names" (list)
    old_var_name = data.get("var_name")
    tm.var_names = list(data.get("var_names", [old_var_name] if old_var_name else []))
    if tm.is_nested and data.get("offsets") is not None:
        tm.offsets = torch.tensor(data["offsets"], dtype=torch.int64)
    else:
        # Mirror meta.py: ``_init_default_tensor`` / ``_init_dtensor`` set
        # ``offsets = None``; non-nested deserialised tensors must carry the
        # attribute or downstream reads raise AttributeError.
        tm.offsets = None
    return tm


# ---------------------------------------------------------------------------
# ModuleMeta
# ---------------------------------------------------------------------------


def _serialize_module_meta(mm: ModuleMeta) -> dict[str, Any]:
    return {
        "id": mm.id,
        "prefix": mm.prefix,
        # The class itself: FQN-only; the loader re-imports it.
        "module_cls": _encode_callable(mm.module),
        "physical_resources": list(mm.physical_resources),
        "module_kind": mm.module_kind,
        "op_name": mm.op_name,
        # params_meta are TensorMeta references
        "param_meta_ids": [tm.id for tm in mm.params_meta],
        # Constructor args / kwargs may contain arbitrary Python objects
        "args": {"__pickle__": _pickle_encode(mm.args)},
        "kwargs": {"__pickle__": _pickle_encode(mm.kwargs)},
        "consumer_stages": [_stage_key(mid, st) for mid, st in mm.consumer_stages],
        "var_names": list(getattr(mm, "var_names", [])),
        "enable_gradw": mm.enable_gradw,
    }


def _deserialize_module_meta(
    data: dict[str, Any], tensor_reg: dict[int, TensorMeta]
) -> ModuleMeta:
    mm: ModuleMeta = object.__new__(ModuleMeta)
    mm.id = data["id"]
    mm.prefix = data["prefix"]
    mm.module = _decode_callable(data["module_cls"])
    mm.physical_resources = migrate_resources(
        data.get("physical_resources", data.get("physical_resource"))
    )
    mm.module_kind = data["module_kind"]
    mm.op_name = data["op_name"]
    mm.params_meta = [tensor_reg[tid] for tid in data["param_meta_ids"]]
    mm.args = _pickle_decode(data["args"]["__pickle__"])
    mm.kwargs = _pickle_decode(data["kwargs"]["__pickle__"])
    mm.consumer_stages = [
        _parse_stage_key(stage_key) for stage_key in data["consumer_stages"]
    ]
    mm.producer_stage = None
    mm.var_names = list(data.get("var_names", []))
    mm.enable_gradw = data["enable_gradw"]
    return mm


# ---------------------------------------------------------------------------
# CPUObjectMeta
# ---------------------------------------------------------------------------


def _serialize_cpu_object_meta(com: CPUObjectMeta) -> dict[str, Any]:
    return {
        "id": com.id,
        # cls / args / kwargs allow runtime re-instantiation of the object
        "cls": _encode_callable(com.cls) if com.cls is not None else None,
        "args": [_encode_cpu_arg(a) for a in (com.args or [])],
        "kwargs": {k: _encode_cpu_arg(v) for k, v in (com.kwargs or {}).items()},
        # object: only serialize Python builtins and _MeshPlaceholder;
        # rank-specific / non-serializable objects (Work, DeviceMesh,
        # AllGatherTokenDispatcher, ...) are stored as null.
        "object": _encode_cpu_object_value(com.object),
        "object_tag": com.object_tag,
        "var_names": list(getattr(com, "var_names", [])),
        "consumer_stages": [_stage_key(mid, st) for mid, st in com.consumer_stages],
        "is_input": com.is_input,
    }


def _deserialize_cpu_object_meta(data: dict[str, Any]) -> CPUObjectMeta:
    com: CPUObjectMeta = object.__new__(CPUObjectMeta)
    com.id = data["id"]
    cls_data = data.get("cls")
    com.cls = _decode_callable(cls_data) if cls_data is not None else None
    com.args = [_decode_cpu_arg(a) for a in data.get("args", [])]
    com.kwargs = {k: _decode_cpu_arg(v) for k, v in data.get("kwargs", {}).items()}
    com.object = _decode_cpu_object_value(data.get("object"))
    com.object_tag = data.get("object_tag")
    com.var_names = list(data.get("var_names", []))
    com.consumer_stages = [
        _parse_stage_key(stage_key) for stage_key in data["consumer_stages"]
    ]
    com.producer_stage = None
    com.is_input = data.get("is_input", False)
    return com


# ---------------------------------------------------------------------------
# FuncMeta
# ---------------------------------------------------------------------------


def _serialize_func_meta(fm: FuncMeta, regs: _Registries) -> dict[str, Any]:
    return {
        "id": fm.id,
        "func": _encode_callable(fm.func),
        "args_meta": _encode_meta_list(fm.args_meta),
        "kwargs_meta": _encode_meta_dict(fm.kwargs_meta),
        "consumer_stages": [[mid, st.name] for mid, st in fm.consumer_stages],
    }


def _deserialize_func_meta(data: dict[str, Any], regs: _Registries) -> FuncMeta:
    fm: FuncMeta = object.__new__(FuncMeta)
    fm.id = data["id"]
    fm.func = _decode_callable(data["func"])
    fm.args_meta = _decode_meta_list(data["args_meta"], regs)
    fm.kwargs_meta = _decode_meta_dict(data["kwargs_meta"], regs)
    fm.consumer_stages = [
        (mid, StageType[st_name]) for mid, st_name in data["consumer_stages"]
    ]
    return fm


# ---------------------------------------------------------------------------
# StageStatistics  (Metric = mean/std; plain numerics)
# ---------------------------------------------------------------------------


def _serialize_metric(m: Metric) -> dict[str, Any]:
    return {"mean": m.mean, "std": m.std}


def _deserialize_metric(data: dict[str, Any]) -> Metric:
    return Metric(mean=data["mean"], std=data["std"])


def _serialize_allocation_record(r: AllocationRecord) -> dict[str, Any]:
    return {
        "addr": r.addr,
        "size_bytes": r.size_bytes,
        "op_name": r.op_name,
        "alloc_time_us": r.alloc_time_us,
        "free_time_us": r.free_time_us,
        "is_transient": r.is_transient,
    }


def _deserialize_allocation_record(d: dict[str, Any]) -> AllocationRecord:
    return AllocationRecord(
        addr=d["addr"],
        size_bytes=d["size_bytes"],
        op_name=d["op_name"],
        alloc_time_us=d.get("alloc_time_us"),
        free_time_us=d.get("free_time_us"),
        is_transient=d["is_transient"],
    )


def _serialize_stage_statistics(ss: StageStatistics) -> dict[str, Any]:
    return {
        "cpu": _serialize_metric(ss.cpu),
        "gpu": _serialize_metric(ss.gpu),
        "allocated_bytes": _serialize_metric(ss.allocated_bytes),
        "transient_bytes": _serialize_metric(ss.transient_bytes),
        "persistent_bytes": _serialize_metric(ss.persistent_bytes),
        "total_allocations": _serialize_metric(ss.total_allocations),
        "transient_allocations": ss.transient_allocations,
    }


def _deserialize_stage_statistics(data: dict[str, Any]) -> StageStatistics:
    return StageStatistics(
        cpu=_deserialize_metric(data["cpu"]),
        gpu=_deserialize_metric(data["gpu"]),
        allocated_bytes=_deserialize_metric(data["allocated_bytes"]),
        persistent_bytes=(
            _deserialize_metric(data["persistent_bytes"])
            if "persistent_bytes" in data
            else Metric(mean=0.0, std=0.0)
        ),
        transient_bytes=_deserialize_metric(data["transient_bytes"]),
        total_allocations=_deserialize_metric(data["total_allocations"]),
        transient_allocations=data["transient_allocations"],
    )


# ---------------------------------------------------------------------------
# StageMeta
# ---------------------------------------------------------------------------


def _stage_key(stage_id: str, stage_type: StageType) -> str:
    """``"<stage_id>|<StageType.name>"`` — the on-disk stage key.

    ``stage_id`` is unique per forward call site; the matching
    :class:`StageMeta` stores the underlying ``module_id`` separately.
    """
    return f"{stage_id}|{stage_type.name}"


def _parse_stage_key(key: str) -> tuple[str, StageType]:
    stage_id, _, stage_name = key.rpartition("|")
    return stage_id, StageType[stage_name]


def _serialize_meta_source_dict(
    meta_dict: dict[SourceType, MetaList],
) -> dict[str, list[dict[str, Any]]]:
    """Serialize ``inputs_meta_dict`` / ``outputs_meta_dict``."""
    return {
        src_type.name: _encode_meta_list(meta_list)
        for src_type, meta_list in meta_dict.items()
    }


def _deserialize_meta_source_dict(
    data: dict[str, Any], regs: _Registries
) -> dict[SourceType, MetaList]:
    return {
        SourceType[src_name]: _decode_meta_list(meta_list, regs)
        for src_name, meta_list in data.items()
    }


def _serialize_stage_meta(
    stage_id: str, stage_type: StageType, sm: StageMeta
) -> dict[str, Any]:
    return {
        # ``stage_id`` is unique per forward call site; ``module_id`` points
        # back to the underlying module instance (multiple stages can share
        # one ``module_id``).
        "stage_id": stage_id,
        "module_id": sm.module_id,
        "stage_type": stage_type.name,
        "prefix": sm.prefix,
        "module_name": sm.module_name,
        "op_name": sm.op_name,
        "physical_resources": list(sm.physical_resources),
        "stage_requires_grad": sm.stage_requires_grad,
        # fn: the original (possibly undecorated) callable; stored as FQN only.
        "fn": _encode_callable(sm.fn),
        "inputs_meta_dict": _serialize_meta_source_dict(sm.inputs_meta_dict),
        "outputs_meta_dict": _serialize_meta_source_dict(sm.outputs_meta_dict),
        "args_meta": _serialize_collection_meta(sm.args_meta),
        "kwargs_meta": _serialize_collection_meta(sm.kwargs_meta),
        # profiling stats (absent when not profiled)
        "stage_statistics": (
            _serialize_stage_statistics(sm.stage_statistics)
            if sm.stage_statistics is not None
            else None
        ),
        "allocation_records": [
            _serialize_allocation_record(r) for r in sm.allocation_records
        ],
    }


def _deserialize_stage_meta(
    data: dict[str, Any], regs: _Registries
) -> tuple[tuple[str, StageType], StageMeta]:
    stage_id = data["stage_id"]
    stage_type = StageType[data["stage_type"]]
    sm: StageMeta = object.__new__(StageMeta)
    sm.module_id = data["module_id"]
    sm.prefix = data["prefix"]
    sm.module_name = data["module_name"]
    sm.op_name = data["op_name"]
    sm.physical_resources = migrate_resources(
        data.get("physical_resources", data.get("physical_resource"))
    )
    sm.stage_requires_grad = data.get("stage_requires_grad", False)
    sm.fn = _decode_callable(data["fn"])
    sm.inputs_meta_dict = _deserialize_meta_source_dict(data["inputs_meta_dict"], regs)
    sm.outputs_meta_dict = _deserialize_meta_source_dict(
        data["outputs_meta_dict"], regs
    )
    sm.args_meta = _deserialize_collection_meta(data["args_meta"], regs)
    sm.kwargs_meta = _deserialize_collection_meta(data["kwargs_meta"], regs)
    stage_stats_data = data.get("stage_statistics")
    sm.stage_statistics = (
        _deserialize_stage_statistics(stage_stats_data)
        if stage_stats_data is not None
        else None
    )
    sm.allocation_records = [
        _deserialize_allocation_record(r) for r in data.get("allocation_records", [])
    ]
    return (stage_id, stage_type), sm


# ---------------------------------------------------------------------------
# Top-level serialize / deserialize
# ---------------------------------------------------------------------------


def validate_dynamic_group_shapes(tensors: dict[int, TensorMeta]) -> None:
    groups: dict[str, dict[tuple[int, ...], list[int]]] = {}
    for tensor_id, tensor_meta in tensors.items():
        if tensor_meta.dynamic_group_name is None:
            continue
        shape_to_ids = groups.setdefault(tensor_meta.dynamic_group_name, {})
        shape_to_ids.setdefault(tuple(tensor_meta.shape), []).append(tensor_id)

    invalid = {name: shapes for name, shapes in groups.items() if len(shapes) > 1}
    if not invalid:
        return
    details = "; ".join(
        f"{name!r}: "
        + ", ".join(
            f"shape={shape}, tensor_ids={tensor_ids[:5]}"
            for shape, tensor_ids in sorted(shapes.items())
        )
        for name, shapes in sorted(invalid.items())
    )
    raise ValueError(f"Dynamic tensor groups contain multiple shapes: {details}")


def propagate_dynamic_groups(info: PPMetaObjectsInfo) -> None:
    """Carry exact-shape dynamic annotations through forward stage boundaries.

    Pipeline partitioning may place any registered operation on another rank. A
    tensor between two explicitly annotated VLM outputs therefore also needs a
    dynamic group when the operation preserves its complete shape; otherwise a
    recv allocates the profiled shape and silently restores the profiled dynamic
    extent.  Restricting propagation to an unambiguous, exact-shape input group
    preserves the invariant that every tensor in one group has the same shape.
    """
    changed = True
    while changed:
        changed = False
        for (_stage_id, stage_type), stage_meta in info.pp_stages_meta.items():
            if stage_type != StageType.FORWARD:
                continue
            inputs = stage_meta.inputs_meta_dict.get(SourceType.FWD_OUTPUT, [])
            dynamic_inputs = [
                tensor
                for tensor in inputs
                if isinstance(tensor, TensorMeta)
                and tensor.dynamic_group_name is not None
            ]
            for output in stage_meta.outputs_meta_dict.get(SourceType.FWD_OUTPUT, []):
                if (
                    isinstance(output, TensorMeta)
                    and output.dynamic_group_name is not None
                ):
                    if output.grad is not None:
                        output.grad.dynamic_group_name = output.dynamic_group_name
                    continue
                if not isinstance(output, TensorMeta):
                    continue
                matching_groups = {
                    tensor.dynamic_group_name
                    for tensor in dynamic_inputs
                    if tensor.shape == output.shape
                }
                if len(matching_groups) == 1:
                    output.dynamic_group_name = matching_groups.pop()
                    if output.grad is not None:
                        output.grad.dynamic_group_name = output.dynamic_group_name
                    changed = True


def serialize(info: PPMetaObjectsInfo) -> dict[str, Any]:
    """Convert *info* into a JSON-serialisable dictionary.

    The returned dict can be written to disk with :func:`json.dump`.
    """
    if info.loss_tensor_id is not None:
        info.get_loss_tensor_meta()
    propagate_dynamic_groups(info)
    validate_dynamic_group_shapes(info.id_to_tensor_meta)
    doc: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "parallelism": info.parallelism,
        "loss_tensor_id": info.loss_tensor_id,
    }

    # --- tensors (flat by id) ---
    doc["tensors"] = {
        str(tid): _serialize_tensor_meta(tm)
        for tid, tm in info.id_to_tensor_meta.items()
    }

    # --- modules (flat by id) ---
    doc["modules"] = {
        mid: _serialize_module_meta(mm) for mid, mm in info.modules_meta.items()
    }

    # --- cpu objects (flat by id) ---
    doc["cpu_objects"] = {
        str(oid): _serialize_cpu_object_meta(com)
        for oid, com in info.id_to_cpu_object_meta.items()
    }

    # --- func metas (flat by id; need registries for args_meta refs) ---
    # regs: _Registries = {
    #     "tensor": info.id_to_tensor_meta,
    #     "module": info.modules_meta,
    #     "cpu": info.id_to_cpu_object_meta,
    #     # "func": info.id_to_func_meta,
    # }
    # doc["func_metas"] = {
    #     str(fid): _serialize_func_meta(fm, regs)
    #     for fid, fm in info.id_to_func_meta.items()
    # }

    # --- stages (keyed as "<stage_id>|<StageType.name>") ---
    doc["stages"] = {
        _stage_key(sid, st): _serialize_stage_meta(sid, st, sm)
        for (sid, st), sm in info.pp_stages_meta.items()
    }

    # --- storage map ---
    doc["storage_map"] = {
        str(sid): tids for sid, tids in info.storage_id_to_tensor_meta_id.items()
    }

    return doc


def deserialize(doc: dict[str, Any]) -> PPMetaObjectsInfo:
    """Reconstruct a :class:`PPMetaObjectsInfo` from a serialised dictionary."""
    if doc.get("format_version") not in ("5", FORMAT_VERSION):
        raise ValueError(
            f"Unsupported format_version {doc.get('format_version')!r}; "
            f"expected {FORMAT_VERSION!r}"
        )

    # Pass 1 - TensorMeta without grad links
    tensor_reg: dict[int, TensorMeta] = {}
    for tdata in doc["tensors"].values():
        tm = _deserialize_tensor_meta_pass1(tdata)
        tensor_reg[tm.id] = tm

    # Pass 2 - resolve TensorMeta.grad links
    for raw_id, tdata in doc["tensors"].items():
        grad_id = tdata["grad_id"]
        if grad_id is not None:
            tensor_reg[int(raw_id)].grad = tensor_reg[grad_id]
    validate_dynamic_group_shapes(tensor_reg)

    # Modules (need tensor_reg for params_meta)
    module_reg: dict[str, ModuleMeta] = {}
    for mid, mdata in doc["modules"].items():
        mm = _deserialize_module_meta(mdata, tensor_reg)
        module_reg[mid] = mm

    # CPU objects
    cpu_reg: dict[int, CPUObjectMeta] = {}
    for cdata in doc["cpu_objects"].values():
        com = _deserialize_cpu_object_meta(cdata)
        cpu_reg[com.id] = com

    # Func metas (built incrementally; funcs don't reference each other)
    func_reg: dict[int, FuncMeta] = {}
    regs: _Registries = {
        "tensor": tensor_reg,
        "module": module_reg,
        "cpu": cpu_reg,
        "func": func_reg,
    }
    # for fdata in doc["func_metas"].values():
    #     fm = _deserialize_func_meta(fdata, regs)
    #     func_reg[fm.id] = fm

    # Stages - use OrderedDict to preserve schedule order
    pp_stages_meta: OrderedDict[tuple[str, StageType], StageMeta] = OrderedDict()
    for sdata in doc["stages"].values():
        stage_key, sm = _deserialize_stage_meta(sdata, regs)
        pp_stages_meta[stage_key] = sm

    # Storage map
    storage_map: dict[int, list[int]] = {
        int(sid): tids for sid, tids in doc["storage_map"].items()
    }

    info = PPMetaObjectsInfo(
        modules_meta=module_reg,
        pp_stages_meta=pp_stages_meta,
        storage_id_to_tensor_meta_id=storage_map,
        id_to_tensor_meta=tensor_reg,
        id_to_cpu_object_meta=cpu_reg,
        parallelism=doc.get("parallelism"),
        loss_tensor_id=doc.get("loss_tensor_id"),
        # id_to_func_meta=func_reg,
    )
    if info.loss_tensor_id is not None:
        info.get_loss_tensor_meta()
    propagate_dynamic_groups(info)
    validate_dynamic_group_shapes(tensor_reg)
    return info


# ---------------------------------------------------------------------------
# Convenience I/O
# ---------------------------------------------------------------------------


def save(info: PPMetaObjectsInfo, path: str | Path) -> None:
    """Serialise *info* and write it as an indented JSON file at *path*."""
    doc = serialize(info)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)


def load(path: str | Path) -> PPMetaObjectsInfo:
    """Load and deserialise a :class:`PPMetaObjectsInfo` from a JSON file."""
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    return deserialize(doc)
