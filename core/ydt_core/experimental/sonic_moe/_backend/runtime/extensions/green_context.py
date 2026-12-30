from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from torch.utils.cpp_extension import load


@lru_cache(maxsize=1)
def load_extension() -> Any:
    root = Path(__file__).resolve().parent / "csrc"
    return load(
        name="ydt_sonic_moe_green_context_ext",
        sources=[str(root / "green_context.cpp")],
        extra_include_paths=["/usr/local/cuda/include"],
        extra_cflags=["-O3"],
        extra_ldflags=["-L/usr/local/cuda/lib64", "-lcuda", "-lcublas"],
        verbose=False,
    )


__all__ = ["load_extension"]
