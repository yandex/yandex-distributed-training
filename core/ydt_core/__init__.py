import pathlib
from typing import Any

import cattrs
from cattrs.gen import override

from .yt import YTConfig, YTPath

cattrs.global_converter.forbid_extra_keys = True
cattrs.global_converter.omit_if_default = True

# A missing yt_config inherits from its parent. Keep it absent even when
# saving a full config, so it remains distinct from an explicit null.
cattrs.global_converter.type_overrides[YTConfig | None] = override(  # type: ignore[index]
    omit_if_default=True
)


@cattrs.global_converter.register_structure_hook
def path_structure_hook(val: str | dict[str, Any], _: Any) -> pathlib.Path | YTPath:
    return (
        cattrs.structure(val, pathlib.Path)
        if isinstance(val, str)
        else cattrs.structure(val, YTPath)
    )


@cattrs.global_converter.register_structure_hook
def optional_path_structure_hook(
    val: str | dict[str, Any] | None, _: Any
) -> pathlib.Path | YTPath | None:
    return (
        None
        if val is None
        else (
            cattrs.structure(val, pathlib.Path)
            if isinstance(val, str)
            else cattrs.structure(val, YTPath)
        )
    )
