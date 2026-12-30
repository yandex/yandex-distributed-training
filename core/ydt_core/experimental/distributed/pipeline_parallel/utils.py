# ruff: noqa: PLC0415
# Lazy imports avoid cycles between metadata capture and host adapters.
from collections.abc import Callable, Iterable
from typing import Any, cast, overload

import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.utils._pytree import tree_flatten


class ScalarProxy:
    """Marker mixin for a *proxied* scalar used during PP meta-run.

    A proxied scalar is a distinct, transparent stand-in for a batch-supplied
    ``int``/``str``/``bool`` (cf. ``torch.fx.Proxy`` -- but transparent: it
    subclasses the real type instead of recording ops symbolically). The point
    is *distinct object identity*: interned singletons (``0``, ``True``, small
    ints, interned strings) share one Python object, so the meta object
    generator -- which tags by identity -- cannot otherwise tell an op's own
    literal constant (e.g. ``roll``'s ``dims=0``) apart from a batch scalar that
    happens to equal it. Wrapping every batch scalar in its own proxy gives each
    *flowing* value a unique identity that links across the many parameter names
    it travels under, while op literals stay raw and never collide.

    Proxies never escape the meta run: they are materialized back to the real
    value (see :func:`materialize`) at op boundaries
    (``meta_run.materialization.materialize_collection``), when stored in metadata
    (``create_cpu_object_metadata``), and at runtime.
    """

    proxy_base: type


_PROXY_TYPE_CACHE: dict[type, type] = {}


def _proxy_type_for(base: type) -> type:
    cls = _PROXY_TYPE_CACHE.get(base)
    if cls is None:
        # marker first so isinstance(x, ScalarProxy) is unambiguous; ``base``
        # supplies the instance layout and all transparent behaviour.
        cls = type(f"ScalarProxy_{base.__name__}", (ScalarProxy, base), {})
        _PROXY_TYPE_CACHE[base] = cls
    return cls


def proxy_scalar(value: Any) -> Any:
    """Wrap an ``int``/``str``/``bool`` in a transparent distinct-identity proxy.

    ``bool`` is proxied as an ``int`` subclass (``bool`` itself is not
    subclassable); ``proxy_base`` records the original type so :func:`materialize`
    restores it faithfully. Any other value is returned unchanged -- an
    already-proxied value, ``None`` (``is None`` cannot be faked), floats, tensors,
    modules, arbitrary objects, and containers all already have reliable
    identity, so they need no proxy.
    """
    if isinstance(value, ScalarProxy):
        return value
    orig_type = type(value)
    if orig_type is bool:
        proxy = _proxy_type_for(int)(int(value))
    elif orig_type is int or orig_type is str:
        proxy = _proxy_type_for(orig_type)(value)
    else:
        return value
    proxy.proxy_base = orig_type
    return proxy


def materialize(value: Any) -> Any:
    """Recover the real value from a scalar proxy; pass-through otherwise."""
    if isinstance(value, ScalarProxy):
        return value.proxy_base(value)
    return value


@overload
def detach_tensors(tensors: torch.Tensor) -> tuple[torch.Tensor]: ...


@overload
def detach_tensors[T](tensors: Iterable[T]) -> tuple[T, ...]: ...


def detach_tensors(tensors: Iterable[Any] | torch.Tensor) -> tuple[Any, ...]:
    if isinstance(tensors, torch.Tensor):
        return (tensors.detach().requires_grad_(tensors.requires_grad),)
    tensors_detached = []
    for tensor in tensors:
        if isinstance(tensor, torch.Tensor) and tensor.is_floating_point():
            tensor_detached = tensor.detach().requires_grad_(tensor.requires_grad)
            tensors_detached.append(tensor_detached)
        else:
            tensors_detached.append(tensor)
    return tuple(tensors_detached)


@overload
def list_wrap_tensor(tensor: torch.Tensor) -> list[torch.Tensor]: ...


@overload
def list_wrap_tensor[T](tensor: Iterable[T]) -> list[T]: ...


def list_wrap_tensor(tensor: torch.Tensor | Iterable[Any]) -> list[Any]:
    if isinstance(tensor, torch.Tensor):
        return [tensor]
    else:
        return list(tensor)


def find_real_init(cls: type) -> Callable[..., Any] | None:
    """Finds the actual __init__ method that will be called on instantiation."""
    for base in cls.mro():
        if "__init__" in base.__dict__:
            init_in_dict = base.__dict__["__init__"]
            # Bypassing the Protocol's _no_init_or_replace_init placeholder
            if not getattr(init_in_dict, "__name__", "").startswith("_no_init"):
                return cast("Callable[..., Any]", init_in_dict)

    return None  # Should not happen, will at least find object.__init__


def get_storage(tensor: torch.Tensor) -> torch.UntypedStorage:
    from .meta_run.stage_controller import StageController

    state = StageController().analysis_state
    if state is not None:
        operations = state.operations
    else:
        from ydt_core.experimental.distributed.pp_tensor_ops import (
            build_ydt_tensor_operations,
        )

        operations = build_ydt_tensor_operations()
    return operations.resolve(tensor).storage(tensor)


def flatten_pytree_leaves(collection: Any) -> list[Any]:
    leaves, _ = tree_flatten(collection)
    return leaves


def mesh_to_resources(
    mesh: DeviceMesh | None, local_world_size: int | None = None
) -> list[str]:
    from ydt_core.experimental.distributed.pipeline_parallel.resources import (
        collective_resources,
        mesh_topology,
    )

    return list(collective_resources(mesh_topology(mesh, local_world_size)))
