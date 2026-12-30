from collections import defaultdict
from collections.abc import Mapping
from fnmatch import fnmatchcase

import torch
import torch.nn as nn

from ydt_core.adapters import get_named_modules


def get_checkpoint_preserved_fqns(model: nn.Module) -> set[str]:
    names: set[str] = set()
    patterns: set[tuple[str, str]] = set()
    parameter_names: dict[int, list[str]] = defaultdict(list)
    for fqn, module in get_named_modules(model, remove_duplicate=False):
        prefix = f"{fqn}." if fqn else ""
        names.update(
            f"{prefix}{name}"
            for name, _ in module.named_buffers(recurse=False, remove_duplicate=False)
            if name not in module._non_persistent_buffers_set
        )
        for name, param in module.named_parameters(
            recurse=False, remove_duplicate=False
        ):
            parameter_names[id(param)].append(f"{prefix}{name}")
        config = getattr(module, "config", None)
        preserve: tuple[str, ...] | None = getattr(
            config, "preserve_dtype_params", None
        )
        if preserve is not None:
            patterns.update((prefix, name) for name in preserve if "*" in name)
            names.update(f"{prefix}{name}" for name in preserve if "*" not in name)
        elif isinstance(module, (nn.LayerNorm, nn.RMSNorm)):
            names.update(
                f"{prefix}{name}" for name, _ in module.named_parameters(recurse=False)
            )
    # Reload writes all aliases into the same parameter, so every alias needs its precision.
    for aliases in parameter_names.values():
        if not names.isdisjoint(aliases) or any(
            name.startswith(prefix) and fnmatchcase(name[len(prefix) :], pattern)
            for name in aliases
            for prefix, pattern in patterns
        ):
            names.update(aliases)
    return names


def model_checkpoint_dtype(
    fqn: str,
    source_dtype: torch.dtype,
    save_dtype: torch.dtype,
    preserved_fqns: set[str],
) -> torch.dtype:
    return (
        save_dtype
        if source_dtype.is_floating_point and fqn not in preserved_fqns
        else source_dtype
    )


def get_checkpoint_save_dtypes(
    model: nn.Module, state_dict: Mapping[str, torch.Tensor], dtype: torch.dtype
) -> dict[str, torch.dtype]:
    preserved_fqns = get_checkpoint_preserved_fqns(model)
    return {
        fqn: model_checkpoint_dtype(fqn, tensor.dtype, dtype, preserved_fqns)
        for fqn, tensor in state_dict.items()
    }
