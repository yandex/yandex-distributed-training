import re
from collections.abc import Set

from torch import Tensor, nn

from ydt_core.experimental.optim.optimizers2d.per_head import (
    PER_HEAD_SUFFIX,
    PerHeadOptimizer2dModule,
)


def resolve_per_head_keys(
    model: nn.Module, params: Set[Tensor], param_name_regex: str | None
) -> dict[Tensor, str]:
    """Resolve per-head transform keys across tied aliases."""
    if param_name_regex is None:
        return {}
    pattern = re.compile(param_name_regex)
    selected: dict[Tensor, tuple[str, tuple[int, int]]] = {}
    for prefix, module in model.named_modules(remove_duplicate=False):
        if not isinstance(module, PerHeadOptimizer2dModule):
            continue
        for local_name, weight in module.named_parameters(remove_duplicate=False):
            if weight not in params:
                continue
            name = (f"{prefix}.{local_name}" if prefix else local_name).replace(
                "_checkpoint_wrapped_module.", ""
            )
            if not pattern.search(name):
                continue
            layout = module.head_layout_for(
                local_name.replace("_checkpoint_wrapped_module.", "")
            )
            if layout is None:
                continue
            alias, alias_layout = selected.setdefault(weight, (name, layout))
            if alias_layout != layout:
                raise ValueError(
                    f"Conflicting per-head Muon layouts for {alias} and {name}"
                )
    return {
        weight: name + ".G_full" + PER_HEAD_SUFFIX
        for weight, (name, _) in selected.items()
    }
