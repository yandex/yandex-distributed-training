from __future__ import annotations

import contextlib
import contextvars
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch
from torch.utils._python_dispatch import TorchDispatchMode, _get_current_dispatch_mode
from torch.utils._pytree import tree_flatten

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from types import TracebackType

_INSTRUMENTATION_OPS = {
    torch.ops.profiler._record_function_enter_new.default,
    torch.ops.profiler._record_function_exit.default,
    torch.ops.profiler._record_function_exit._RecordFunction,
}


class UnwrappedPPTensorOperationError(RuntimeError):
    """Raised when meta-run model computation escapes a PP wrapper."""


@dataclass(frozen=True)
class _BoundaryTensorInfo:
    module_id: str
    producer: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device
    requires_grad: bool


_allow_depth: contextvars.ContextVar[int] = contextvars.ContextVar(
    "pp_meta_run_allow_tensor_operations",
    default=0,
)
_boundary_tensors: contextvars.ContextVar[
    dict[int, tuple[weakref.ReferenceType[torch.Tensor], _BoundaryTensorInfo]] | None
] = contextvars.ContextVar("pp_meta_run_boundary_tensors", default=None)


def _tensor_leaves(collection: Any) -> list[torch.Tensor]:
    leaves, _ = tree_flatten(collection)
    return [leaf for leaf in leaves if isinstance(leaf, torch.Tensor)]


@contextlib.contextmanager
def allow_pp_tensor_operations() -> Generator[None, None, None]:
    """Temporarily allow dispatcher operations owned by a PP wrapper."""
    token = _allow_depth.set(_allow_depth.get() + 1)
    suspended: list[_RequirePPWrapperDispatchMode] = []
    try:
        # A permissive dispatch handler still makes Dynamo skip compilation.
        # Use the mode lifecycle to restore its compiler flags, not just its stack.
        while isinstance(
            mode := _get_current_dispatch_mode(), _RequirePPWrapperDispatchMode
        ):
            cast(
                "Callable[[type[BaseException] | None, BaseException | None, TracebackType | None], None]",
                mode.__exit__,
            )(None, None, None)
            suspended.append(mode)
        yield
    finally:
        for mode in reversed(suspended):
            cast("Callable[[], TorchDispatchMode]", mode.__enter__)()
        _allow_depth.reset(token)


def register_pp_boundary_outputs(
    outputs: Any,
    *,
    module_id: str,
    producer: str,
) -> None:
    """Record caller-visible outputs for an actionable missing-wrapper error."""
    registry = _boundary_tensors.get()
    if registry is None:
        return
    active_registry = registry
    for tensor in _tensor_leaves(outputs):
        tensor_id = id(tensor)
        info = _BoundaryTensorInfo(
            module_id=str(module_id),
            producer=producer,
            shape=tuple(tensor.shape),
            dtype=tensor.dtype,
            device=tensor.device,
            requires_grad=tensor.requires_grad,
        )

        def remove(
            reference: weakref.ReferenceType[torch.Tensor],
            *,
            registered_id: int = tensor_id,
            registered_registry: dict[
                int,
                tuple[
                    weakref.ReferenceType[torch.Tensor],
                    _BoundaryTensorInfo,
                ],
            ] = active_registry,
        ) -> None:
            current = registered_registry.get(registered_id)
            if current is not None and current[0] is reference:
                registered_registry.pop(registered_id, None)

        active_registry[tensor_id] = (weakref.ref(tensor, remove), info)


def _lookup_boundary_tensor(tensor: torch.Tensor) -> _BoundaryTensorInfo | None:
    registry = _boundary_tensors.get()
    if registry is None:
        return None
    entry = registry.get(id(tensor))
    if entry is None:
        return None
    reference, info = entry
    if reference() is tensor:
        return info
    registry.pop(id(tensor), None)
    return None


def _format_error(func: Any, args: Any, kwargs: Any, phase: str) -> str:
    lines = [
        f"Tensor operation {func} ran outside a pipeline-parallel wrapper "
        f"during PP meta-run {phase}.",
        "",
        "All tensor computation in the guarded model/loss forward must belong "
        "to a PP stage.",
    ]
    for tensor in _tensor_leaves((args, kwargs)):
        info = _lookup_boundary_tensor(tensor)
        if info is None:
            continue
        lines.extend(
            [
                f"The operation consumed an output of {info.producer} "
                f"(module_id={info.module_id}, shape={info.shape}, "
                f"dtype={info.dtype}, device={info.device}, "
                f"requires_grad={info.requires_grad}).",
                "",
            ]
        )
        break
    else:
        lines.extend(
            [
                "No wrapped producer was found. The operation may consume a "
                "batch input or create a tensor directly in unwrapped model code.",
                "",
            ]
        )
    lines.append(
        "Wrap this operation or its enclosing module with a PP module/function "
        "decorator, or move it inside an existing wrapped stage."
    )
    return "\n".join(lines)


class _RequirePPWrapperDispatchMode(TorchDispatchMode):  # type: ignore[no-untyped-call]
    def __init__(self, phase: str) -> None:
        cast("Callable[[], None]", super().__init__)()
        self.phase = phase

    def __torch_dispatch__(
        self,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        del types
        kwargs = kwargs or {}
        if _allow_depth.get() > 0 or func in _INSTRUMENTATION_OPS:
            return func(*args, **kwargs)
        with allow_pp_tensor_operations():
            message = _format_error(func, args, kwargs, self.phase)
        raise UnwrappedPPTensorOperationError(message)


@contextlib.contextmanager
def require_pp_wrapped_tensor_operations(
    phase: str,
) -> Generator[None, None, None]:
    """Reject dispatcher operations outside PP wrappers in meta-run forward."""
    registry_token = _boundary_tensors.set({})
    try:
        with _RequirePPWrapperDispatchMode(phase):
            yield
    finally:
        _boundary_tensors.reset(registry_token)
