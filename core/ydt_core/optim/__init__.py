from typing import Any

import cattrs
from cattrs.strategies import configure_tagged_union

from ydt_core.experimental.optim.optimizers2d.muon import FastMuonConfig
from ydt_core.experimental.optim.optimizers2d.muon.config import MuonConfig

from ._base import OptimizerConfigBase
from .adam import AdamConfig
from .adamw import AdamWConfig
from .adan import AdanConfig
from .paired import PairedOptimizerConfig
from .sgd import SGDConfig

_SINGLE_OPTIMIZER_TYPE = AdamConfig | AdamWConfig | AdanConfig | SGDConfig

_PAIR_BRANCH_TYPE = _SINGLE_OPTIMIZER_TYPE | MuonConfig | FastMuonConfig

type OptimizerConfigRegistry = _SINGLE_OPTIMIZER_TYPE | PairedOptimizerConfig

_OPTIMIZER_REGISTRY_TYPE = OptimizerConfigRegistry

_PAIRED_ALLOWED_KEYS = {"first", "second"}


def _structure_optimizer_config(val: Any, _: Any) -> OptimizerConfigRegistry:
    if isinstance(val, dict):
        keys = set(val)
        if "first" in keys or "second" in keys:
            if not ("first" in keys and "second" in keys):
                raise ValueError(
                    "Paired optimizer config must define both 'first' and 'second'."
                )
            if "third" in keys:
                raise ValueError(
                    "At most two optimizers are supported (use 'first' and 'second')."
                )
            extra = keys - _PAIRED_ALLOWED_KEYS
            if extra:
                raise ValueError(
                    "When using paired optimizers, allowed top-level keys are "
                    f"{sorted(_PAIRED_ALLOWED_KEYS)!r}; got extra: {sorted(extra)!r}."
                )
            return cattrs.structure(val, PairedOptimizerConfig)
        if "third" in keys:
            raise ValueError(
                "At most two optimizers are supported (use 'first' and 'second')."
            )
    return cattrs.structure(val, _SINGLE_OPTIMIZER_TYPE)  # type: ignore[arg-type]


def _unstructure_optimizer_config(val: OptimizerConfigRegistry) -> Any:
    if isinstance(val, PairedOptimizerConfig):
        return {
            "first": cattrs.unstructure(val.first, _PAIR_BRANCH_TYPE),
            "second": cattrs.unstructure(val.second, _PAIR_BRANCH_TYPE),
        }
    return cattrs.unstructure(val, _SINGLE_OPTIMIZER_TYPE)


configure_tagged_union(
    _SINGLE_OPTIMIZER_TYPE,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
)
configure_tagged_union(
    _PAIR_BRANCH_TYPE,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
)

cattrs.global_converter.register_structure_hook(
    _OPTIMIZER_REGISTRY_TYPE,
    _structure_optimizer_config,
)
cattrs.global_converter.register_unstructure_hook(
    _OPTIMIZER_REGISTRY_TYPE,
    _unstructure_optimizer_config,
)


__all__ = ["OptimizerConfigBase", "OptimizerConfigRegistry", "PairedOptimizerConfig"]
