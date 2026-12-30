from typing import Any

import attrs
import tyro

from ._base import (
    ModuleBase,
    ModuleConfigBase,
    ModuleWithInitWeights,
    ModuleWithOptimizerHook,
    ModuleWithResetParameters,
    register_optimizer_step_post_hooks,
)


def replace_if_missing[ConfigT: attrs.AttrsInstance](
    config: ConfigT, **changes: Any
) -> ConfigT:
    if config is tyro.constructors.MISSING_NONPROP:
        return tyro.constructors.MISSING_NONPROP  # type: ignore[no-any-return]
    return attrs.evolve(
        config,  # type: ignore[misc]
        **{
            k: v
            for k, v in changes.items()
            if (
                hasattr(config, k)
                and (
                    getattr(config, k)
                    in (tyro.MISSING, tyro.constructors.MISSING_NONPROP)
                )
            )
        },
    )


__all__ = [
    "ModuleBase",
    "ModuleConfigBase",
    "ModuleWithInitWeights",
    "ModuleWithOptimizerHook",
    "ModuleWithResetParameters",
    "register_optimizer_step_post_hooks",
    "replace_if_missing",
]
