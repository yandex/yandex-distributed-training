from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard
from torch.nested._internal.nested_tensor import NestedTensor

from .tensor_ops import DefaultTensorOps, TensorOperations, materialize_alias_group

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from torch.distributed.tensor._dtensor_spec import DTensorSpec

    from .tensor_ops import TensorOps


class _DTensorConstructor(Protocol):
    def __call__(
        self, local_tensor: torch.Tensor, spec: DTensorSpec, *, requires_grad: bool
    ) -> DTensor: ...


class TorchDTensorOps:
    def __init__(
        self, *, local_handlers: Mapping[type[torch.Tensor], TensorOps]
    ) -> None:
        self._local_operations = TensorOperations(local_handlers)

    def _local(self, tensor: torch.Tensor) -> torch.Tensor:
        if not isinstance(tensor, DTensor):
            raise TypeError(f"Expected DTensor, got {type(tensor)!r}")
        if any(
            not isinstance(p, (Shard, Replicate, Partial)) for p in tensor.placements
        ):
            raise ValueError(f"Unsupported DTensor placements: {tensor.placements}")
        return tensor._local_tensor

    def storage(self, tensor: torch.Tensor) -> torch.UntypedStorage:
        local = self._local(tensor)
        return self._local_operations.resolve(local).storage(local)

    def analysis_payload(self, tensor: torch.Tensor) -> torch.Tensor:
        local = self._local(tensor)
        return self._local_operations.resolve(local).analysis_payload(local)

    def materialize_aliases(
        self, tensors: Sequence[torch.Tensor], *, device: torch.device
    ) -> None:
        materialize_alias_group(
            [self._local(tensor) for tensor in tensors], device, self._local_operations
        )

    def drop(self, tensor: torch.Tensor) -> None:
        local = self._local(tensor).detach()
        # Outer detach need not detach the local object; never mutate its alias.
        cast("DTensor", tensor)._local_tensor = local
        self._local_operations.resolve(local).drop(local)

    def materialize(
        self, tensor: torch.Tensor, *, device: torch.device
    ) -> torch.Tensor:
        local = self._local(tensor)
        result = self._local_operations.resolve(local).materialize(local, device=device)
        if result is local:
            return tensor
        return cast("_DTensorConstructor", DTensor)(
            result, cast("DTensor", tensor)._spec, requires_grad=tensor.requires_grad
        )

    def dematerialize(self, tensor: torch.Tensor) -> None:
        local = self._local(tensor)
        self._local_operations.resolve(local).dematerialize(local)


class TorchJaggedTensorOps:
    def _values(self, tensor: torch.Tensor) -> torch.Tensor:
        if not isinstance(tensor, NestedTensor) or tensor.layout != torch.jagged:
            raise TypeError("Only jagged NestedTensor is supported")
        for structural in (tensor._offsets, tensor._lengths):
            if structural is not None and (
                structural.is_meta
                or (structural.numel() and not structural.untyped_storage().nbytes())
            ):
                raise ValueError("Jagged offsets and lengths must retain actual values")
        return tensor._values

    def storage(self, tensor: torch.Tensor) -> torch.UntypedStorage:
        return DefaultTensorOps().storage(self._values(tensor))

    def analysis_payload(self, tensor: torch.Tensor) -> torch.Tensor:
        return self._values(tensor)

    def materialize_aliases(
        self, tensors: Sequence[torch.Tensor], *, device: torch.device
    ) -> None:
        DefaultTensorOps().materialize_aliases(
            [self._values(tensor) for tensor in tensors], device=device
        )

    def drop(self, tensor: torch.Tensor) -> None:
        values = self._values(tensor).detach()
        DefaultTensorOps().drop(values)
        cast("NestedTensor", tensor)._values = values

    def materialize(
        self, tensor: torch.Tensor, *, device: torch.device
    ) -> torch.Tensor:
        values = self._values(tensor)
        result = DefaultTensorOps().materialize(values, device=device)
        if result is values:
            return tensor
        nested = cast("NestedTensor", tensor)
        return NestedTensor(
            result,
            nested._offsets,
            lengths=nested._lengths,
            _ragged_idx=nested._ragged_idx,
            requires_grad=tensor.requires_grad,
        )

    def dematerialize(self, tensor: torch.Tensor) -> None:
        DefaultTensorOps().dematerialize(self._values(tensor))
