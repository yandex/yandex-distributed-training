import importlib
from collections.abc import Sequence
from typing import Any

import torch
from torch.utils._pytree import (
    KeyEntry,
    TreeSpec,
    tree_flatten,
    tree_flatten_with_path,
    tree_unflatten,
)

from ydt_core.experimental.distributed.pipeline_parallel.resources import ResourceInput

type ReconstructionSpec = tuple[TreeSpec, list[bool]]


def _leaf_var_name(outer_key: str, path: tuple[KeyEntry, ...]) -> str:
    """Keep the full path so nested containers cannot overwrite sibling leaves.

    Both source_tags and sample_source_indices have an entry at index 0.
    Their field names must remain part of the runtime binding key.
    """
    parts = [outer_key]
    for entry in path:
        for attr in ("name", "key", "idx"):  # GetAttrKey / MappingKey / SequenceKey
            value = getattr(entry, attr, None)
            if value is not None:
                parts.append(str(value))
                break
    return ".".join(parts)


def flatten_named_leaves(inputs: dict[str, Any]) -> list[tuple[str, Any]]:
    """Flatten a ``{field: value}`` batch-inputs dict into ``(leaf_name, leaf)``.

    Recurses through registered dataclasses (e.g. ``SequenceData``) so every
    tensor leaf is surfaced individually. Used identically at meta-run
    (registering is_input leaves) and at runtime (injecting real batch values),
    so the leaf names agree on both sides.
    """
    out: list[tuple[str, Any]] = []
    for key, value in inputs.items():
        for path, leaf in tree_flatten_with_path(value)[0]:
            out.append((_leaf_var_name(key, path), leaf))
    return out


def _import_fqn(fqn: str) -> Any:
    """Import an object by fully-qualified name, walking nested attributes."""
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


class FuncWrapper(torch.nn.Module):
    """Wrapper class for functions to make them compatible with PyTorch modules.

    Takes an FQN string instead of the callable itself so that the constructor
    args stored in ``ModuleMeta`` are plain strings (pickle-safe). The
    callable is resolved by importing the FQN; for ``@pp_func_factory``-decorated
    functions this resolves to the PP wrapper, which in PP contexts is a no-op
    indirection back to the original function.
    """

    def __init__(
        self,
        fn_fqn: str,
        op_name: str | None = None,
        physical_resource: ResourceInput = None,
    ) -> None:
        super().__init__()
        self._fn_fqn = fn_fqn
        self.func = _import_fqn(fn_fqn)
        name = fn_fqn.rsplit(".", 1)[-1]
        self.__name__ = name
        # Semantic op identity used by schedule building (e.g. "residual_add").
        self.pp_op_name = op_name if op_name is not None else name
        self.pp_physical_resource = physical_resource

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.func(*args, **kwargs)


def group_args_kwargs(
    args: Sequence[Any], kwargs: dict[str, Any]
) -> tuple[list[torch.Tensor], list[torch.nn.Module], list[Any]]:
    tensors, modules, cpu_objects = [], [], []
    for arg in args:
        if isinstance(arg, torch.Tensor):
            tensors.append(arg)
        elif isinstance(arg, torch.nn.Module):
            modules.append(arg)
        else:
            cpu_objects.append(arg)
    return tensors, modules, cpu_objects


def flatten_collection(
    collection: Any,
) -> tuple[list[torch.Tensor], list[Any], ReconstructionSpec]:
    """Flatten a collection into a list of tensors and a list of non-tensors.

    Also return a treespec and a mask of whether each leaf is a tensor.
    """
    leaves, treespec = tree_flatten(collection)

    tensors = []
    non_tensors = []
    is_tensor_mask = []

    for leaf in leaves:
        if isinstance(leaf, torch.Tensor):
            tensors.append(leaf)
            is_tensor_mask.append(True)
        else:
            is_tensor_mask.append(False)
            non_tensors.append(leaf)

    reconstruction_spec = (treespec, is_tensor_mask)

    return tensors, non_tensors, reconstruction_spec


def unflatten_collection(
    tensors: Sequence[torch.Tensor],
    non_tensors: Sequence[Any],
    reconstruction_spec: ReconstructionSpec,
) -> Any:
    treespec, is_tensor_mask = reconstruction_spec

    leaves = []
    tensor_idx = 0
    non_tensor_idx = 0

    for is_tensor in is_tensor_mask:
        if is_tensor:
            leaves.append(tensors[tensor_idx])
            tensor_idx += 1
        else:
            leaves.append(non_tensors[non_tensor_idx])
            non_tensor_idx += 1

    return tree_unflatten(leaves, treespec)
