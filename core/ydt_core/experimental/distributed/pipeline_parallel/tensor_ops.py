from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol

import torch

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class TensorOps(Protocol):
    """Representation operations; callers own liveness and analysis ownership."""

    def storage(self, tensor: torch.Tensor) -> torch.UntypedStorage:
        """Validate the representation and return its primary payload storage."""
        ...

    def drop(self, tensor: torch.Tensor) -> None:
        """Release this holder's data references after its asynchronous uses.

        Other holders must retain their values. The caller supplies a holder-local
        wrapper and ensures allocation-stream ordering before the last owner releases
        the allocation.
        """
        ...

    def materialize(
        self, tensor: torch.Tensor, *, device: torch.device
    ) -> torch.Tensor:
        """Preserve resident values or prepare synthetic analysis payload.

        A meta tensor can return a replacement for the caller to bind. Never
        synthesize missing structural values or modify borrowed resident data.
        """
        ...

    def dematerialize(self, tensor: torch.Tensor) -> None:
        """Discard owned synthetic payload while preserving its replay descriptor.

        The caller protects borrowed storage and establishes alias safety.
        This is destructive analysis cleanup, not runtime reference release.
        """
        ...

    def analysis_payload(self, tensor: torch.Tensor) -> torch.Tensor:
        """Return the canonical payload representation without allocation or mutation.

        Preserve primary storage identity. Transparent wrappers delegate recursively;
        representations with coupled auxiliary data, such as FP8 scales, return self.
        The returned tensor's handler owns group materialization.
        """
        ...

    def materialize_aliases(
        self, tensors: Sequence[torch.Tensor], *, device: torch.device
    ) -> None:
        """Initialize a nonempty group over one empty real-device allocation in place.

        Generic analysis validates storage identity and a common canonical handler.
        Validate all representation-specific layouts before mutation, initialize once,
        and keep auxiliary data coherent. Clean partial allocations on failure.
        Tensor replacement and distinct meta aliases are unsupported here.
        """
        ...


def _storage_extent(tensor: torch.Tensor) -> int:
    if tensor.numel() == 0:
        return 0
    return int(
        tensor.storage_offset()
        + 1
        + sum(
            (size - 1) * stride
            for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
        )
    )


def _validate_synthetic_layout(tensor: torch.Tensor) -> None:
    if tensor.numel() == 0:
        return
    # A monotone stride span proves non-overlap, including ordinary sliced views.
    span = 1
    for stride, size in sorted(zip(tensor.stride(), tensor.shape, strict=True)):
        if size <= 1:
            continue
        if stride < span:
            raise ValueError("Cannot initialize overlapping synthetic tensor views")
        span += (size - 1) * stride


class DefaultTensorOps:
    """Operations for explicitly supported ordinary strided tensors."""

    def storage(self, tensor: torch.Tensor) -> torch.UntypedStorage:
        if type(tensor) not in (torch.Tensor, torch.nn.Parameter):
            raise TypeError(
                f"Ordinary tensor operations cannot handle {type(tensor)!r}"
            )
        if tensor.layout != torch.strided or tensor.is_nested:
            raise TypeError(f"Unsupported tensor layout: {tensor.layout}")
        return tensor.untyped_storage()

    def drop(self, tensor: torch.Tensor) -> None:
        self.storage(tensor)
        tensor.data = torch.empty(0, dtype=tensor.dtype, device=tensor.device)

    def materialize(
        self, tensor: torch.Tensor, *, device: torch.device
    ) -> torch.Tensor:
        storage = self.storage(tensor)
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if not tensor.is_meta:
            if tensor.device != device:
                raise ValueError(
                    f"Resident tensor is on {tensor.device}, expected {device}"
                )
            if tensor.numel() == 0 or storage.nbytes() > 0:
                if storage.nbytes() < _storage_extent(tensor) * tensor.element_size():
                    raise ValueError(
                        "Resident storage is too small for its tensor view"
                    )
                return tensor
        if tensor.numel() and not (tensor.is_floating_point() or tensor.is_complex()):
            raise ValueError("Cannot synthesize missing structural tensor values")
        _validate_synthetic_layout(tensor)
        extent = _storage_extent(tensor)
        if tensor.is_meta:
            backing = torch.empty(extent, dtype=tensor.dtype, device=device)
            result = backing.as_strided(
                tensor.shape, tensor.stride(), tensor.storage_offset()
            )
            with torch.no_grad():
                if result.numel():
                    result.normal_()
            return result.requires_grad_(tensor.requires_grad)
        try:
            storage.resize_(extent * tensor.element_size())
            with torch.no_grad():
                tensor.normal_()
        except BaseException as error:
            try:
                storage.resize_(0)
            except BaseException as cleanup_error:
                error.add_note(f"Tensor cleanup failed: {cleanup_error}")
            raise
        return tensor

    def dematerialize(self, tensor: torch.Tensor) -> None:
        storage = self.storage(tensor)
        if not tensor.is_meta and tensor.is_floating_point() and tensor.ndim > 0:
            storage.resize_(0)

    def analysis_payload(self, tensor: torch.Tensor) -> torch.Tensor:
        self.storage(tensor)
        return tensor

    def materialize_aliases(
        self, tensors: Sequence[torch.Tensor], *, device: torch.device
    ) -> None:
        storage = self.storage(tensors[0])
        dtype = tensors[0].dtype
        for tensor in tensors:
            self.storage(tensor)
            _validate_synthetic_layout(tensor)
            if tensor.dtype != dtype or not tensor.is_floating_point():
                raise ValueError("Shared synthetic payload requires one floating dtype")
            if tensor.device != device:
                raise ValueError("Shared synthetic payload is on the wrong device")
        extent = max(_storage_extent(t) for t in tensors)
        try:
            storage.resize_(extent * tensors[0].element_size())
            with torch.no_grad():
                torch.empty(0, dtype=dtype, device=device).set_(
                    storage, 0, (extent,), (1,)
                ).normal_()
        except BaseException as error:
            try:
                storage.resize_(0)
            except BaseException as cleanup_error:
                error.add_note(f"Alias preparation cleanup failed: {cleanup_error}")
            raise


class TensorOperations:
    """Immutable dispatch snapshot; registered handlers must be stateless."""

    def __init__(self, handlers: Mapping[type[torch.Tensor], TensorOps]) -> None:
        self._handlers = MappingProxyType(dict(handlers))

    def resolve(self, tensor: torch.Tensor) -> TensorOps:
        """Find the nearest registered family, without an ordinary-Tensor fallback."""
        tensor_type = type(tensor)
        for base in tensor_type.__mro__:
            if base in (torch.Tensor, torch.nn.Parameter) and base is not tensor_type:
                continue
            if base in self._handlers:
                return self._handlers[base]
        raise TypeError(f"No PP tensor operations registered for {tensor_type!r}")


class TensorOperationsBuilder:
    """Explicit registration with exact-type ordinary tensor defaults."""

    def __init__(self) -> None:
        ordinary = DefaultTensorOps()
        self._handlers: dict[type[torch.Tensor], TensorOps] = {
            torch.Tensor: ordinary,
            torch.nn.Parameter: ordinary,
        }

    def register(self, tensor_type: type[torch.Tensor], ops: TensorOps) -> None:
        """Register a supported tensor family; reject duplicates and non-tensor types."""
        if not isinstance(tensor_type, type) or not issubclass(
            tensor_type, torch.Tensor
        ):
            raise TypeError("Tensor operations require a Tensor subclass")
        if tensor_type in self._handlers:
            raise ValueError(
                f"Tensor operations already registered for {tensor_type!r}"
            )
        self._handlers[tensor_type] = ops

    def build(self) -> TensorOperations:
        """Copy registrations so later builder changes cannot affect this run."""
        return TensorOperations(self._handlers)


def materialize_alias_group(
    tensors: list[torch.Tensor], device: torch.device, operations: TensorOperations
) -> list[torch.Tensor]:
    """Validate an alias group and delegate preparation to its canonical handler."""
    if not tensors:
        raise ValueError("Cannot materialize an empty alias group")
    if len(tensors) == 1:
        tensor = tensors[0]
        return [operations.resolve(tensor).materialize(tensor, device=device)]
    storage = operations.resolve(tensors[0]).storage(tensors[0])
    for tensor in tensors:
        if operations.resolve(tensor).storage(tensor) is not storage:
            raise ValueError("Analysis aliases must share one primary storage")
    if storage.device.type == "meta":
        raise ValueError("Distinct meta tensors sharing storage are not supported")
    if storage.nbytes():
        return [operations.resolve(t).materialize(t, device=device) for t in tensors]
    payloads = [operations.resolve(t).analysis_payload(t) for t in tensors]
    handlers = [operations.resolve(t) for t in payloads]
    handler = handlers[0]
    for payload, payload_handler in zip(payloads, handlers, strict=True):
        if payload_handler.storage(payload) is not storage:
            raise ValueError("Analysis payload must preserve primary storage")
        if payload_handler is not handler:
            raise ValueError("Analysis aliases require one canonical payload handler")
    handler.materialize_aliases(
        list({id(t): t for t in payloads}.values()), device=device
    )
    return tensors
