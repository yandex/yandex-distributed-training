from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, cast
from weakref import WeakValueDictionary

import torch
from torch.utils._pytree import tree_leaves, tree_map

from ydt_core.experimental.distributed.pipeline_parallel.tensor_ops import (
    TensorOperations,
    materialize_alias_group,
)
from ydt_core.experimental.distributed.pipeline_parallel.utils import (
    ScalarProxy,
    materialize,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


class AnalysisState:
    """Run-local ownership; representation handlers remain stateless."""

    def __init__(self, operations: TensorOperations) -> None:
        self.operations = operations
        self.protected: set[torch.UntypedStorage] = set()
        self.aliases: dict[
            torch.UntypedStorage, WeakValueDictionary[int, torch.Tensor]
        ] = {}
        self.models: WeakValueDictionary[int, torch.nn.Module] = WeakValueDictionary()
        self._prepared: list[torch.Tensor] | None = None

    def _tensors(self, collection: Any) -> Iterator[torch.Tensor]:
        for value in tree_leaves(collection):
            if isinstance(value, torch.Tensor):
                yield value
            elif isinstance(value, torch.nn.Module):
                self.models[id(value)] = value
                yield from value.parameters()

    def protect(self, collection: Any) -> None:
        for tensor in self._tensors(collection):
            self.protected.add(self.operations.resolve(tensor).storage(tensor))

    def refresh_buffers(self) -> None:
        for model in list(self.models.values()):
            self.protect(list(model.buffers()))

    def track_tensor_aliases(self, collection: Any) -> None:
        """Track tensors and module parameters by storage using weak references.

        Reject distinct meta tensors sharing storage; protect tracked models' buffers.
        """
        for tensor in self._tensors(collection):
            storage = self.operations.resolve(tensor).storage(tensor)
            group = self.aliases.setdefault(storage, WeakValueDictionary())
            if storage.device.type == "meta" and group and id(tensor) not in group:
                raise ValueError(
                    "Distinct meta tensors sharing storage are not supported"
                )
            group[id(tensor)] = tensor
        self.refresh_buffers()

    def forget(self, tensor: torch.Tensor) -> None:
        # swap_tensors forbids weakrefs, including our analysis alias entries.
        for group in self.aliases.values():
            group.pop(id(tensor), None)

    def clear(self) -> None:
        self.protected.clear()
        self.aliases.clear()
        self.models.clear()
        self._prepared = None

    @contextmanager
    def operation(self) -> Iterator[None]:
        previous = self._prepared
        prepared: list[torch.Tensor] = []
        self._prepared = prepared
        try:
            yield
        except BaseException as error:
            try:
                self.refresh_buffers()
            except BaseException as cleanup_error:
                error.add_note(f"Analysis cleanup failed: {cleanup_error}")
            else:
                for tensor in reversed(prepared):
                    try:
                        self._dematerialize(tensor)
                    except BaseException as cleanup_error:
                        error.add_note(f"Analysis cleanup failed: {cleanup_error}")
            raise
        finally:
            self._prepared = previous
            self.aliases = {
                storage: group for storage, group in self.aliases.items() if group
            }

    def materialize(self, tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
        ops = self.operations.resolve(tensor)
        storage = ops.storage(tensor)
        group = self.aliases.setdefault(storage, WeakValueDictionary())
        group[id(tensor)] = tensor
        if storage.device.type != "meta":
            # Batch preparation intentionally leaves some structural tensors on CPU.
            device = storage.device
        if storage in self.protected:
            if storage.device.type == "meta" or (
                tensor.numel() and not storage.nbytes()
            ):
                raise ValueError("Borrowed analysis inputs must retain their payload")
            return ops.materialize(tensor, device=device)
        originals = list(group.values())
        results = materialize_alias_group(originals, device, self.operations)
        if self._prepared is not None:
            self._prepared.extend(results)
        for original, result in zip(originals, results, strict=True):
            if original is tensor:
                return result
        raise AssertionError("Materialized tensor is absent from its alias group")

    def dematerialize(self, tensor: torch.Tensor) -> None:
        self.refresh_buffers()
        self._dematerialize(tensor)

    def _dematerialize(self, tensor: torch.Tensor) -> None:
        ops = self.operations.resolve(tensor)
        if ops.storage(tensor) in self.protected:
            return
        if tensor.is_floating_point() and tensor.ndim > 0:
            ops.dematerialize(tensor)


def materialize_collection(
    collection: Any, device: torch.device, *, state: AnalysisState
) -> Any:
    state.track_tensor_aliases(collection)

    def prepare(value: Any) -> Any:
        if isinstance(value, ScalarProxy):
            return materialize(value)
        if isinstance(value, torch.Tensor):
            return state.materialize(value, device)
        if isinstance(value, torch.nn.Module):
            for parameter in value.parameters():
                parameter.grad = None
                result = state.materialize(parameter, device)
                if result is not parameter:
                    replacement = torch.nn.Parameter(
                        result, requires_grad=parameter.requires_grad
                    )
                    state.forget(parameter)
                    cast(
                        "Callable[[torch.Tensor, torch.Tensor], None]",
                        torch.utils.swap_tensors,
                    )(parameter, replacement)
                    state.track_tensor_aliases(parameter)
            return value
        return value

    return tree_map(prepare, collection)


def dematerialize_collection(collection: Any, *, state: AnalysisState) -> Any:
    state.track_tensor_aliases(collection)
    for value in tree_leaves(collection):
        if isinstance(value, torch.Tensor):
            state._dematerialize(value)
        elif isinstance(value, torch.nn.Module):
            for parameter in value.parameters():
                parameter.grad = None
                state._dematerialize(parameter)
    return collection
