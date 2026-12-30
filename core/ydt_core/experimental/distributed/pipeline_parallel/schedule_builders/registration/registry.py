"""Process-local registration with discovery of installed schedule builders."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, is_dataclass
from importlib.metadata import entry_points
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Any

import attrs

if TYPE_CHECKING:
    from collections.abc import Callable

    from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders.schedule_base import (
        Schedule,
    )


@dataclass(frozen=True)
class Registration:
    config_cls: type[Any]
    entrypoint: Callable[[Path, Any], Schedule]


_registry: dict[str, Registration] = {}
_registry_lock = RLock()


def register_schedule[ConfigT](
    name: str,
    config_cls: type[ConfigT],
    entrypoint: Callable[[Path, ConfigT], Schedule],
) -> None:
    """Register a builder explicitly or through an installed registration callback."""
    if not isinstance(name, str) or not name or name.strip() != name:
        raise ValueError("Schedule name must be a nonempty, trimmed string")
    if name in ("native", "default"):
        raise ValueError(f"Schedule name {name!r} is reserved for the native builder")
    if not isinstance(config_cls, type) or not (
        is_dataclass(config_cls) or attrs.has(config_cls)
    ):
        raise TypeError("Schedule configuration must be an attrs or dataclass class")
    if not callable(entrypoint):
        raise TypeError("Schedule entrypoint must be callable")
    if any(
        check(target)
        for target in (entrypoint, getattr(entrypoint, "__call__", None))  # noqa: B004
        for check in (
            inspect.iscoroutinefunction,
            inspect.isgeneratorfunction,
            inspect.isasyncgenfunction,
        )
    ):
        raise TypeError("Schedule entrypoint must be a synchronous function")
    try:
        signature = inspect.signature(entrypoint)
        parameters = tuple(signature.parameters.values())
        if len(parameters) != 2 or any(  # noqa: PLR2004
            parameter.kind
            not in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
            for parameter in parameters
        ):
            raise TypeError("Expected exactly two positional parameters")
        signature.bind(Path("meta_info.json"), object())
    except (TypeError, ValueError) as error:
        raise TypeError(
            "Schedule entrypoint must accept exactly (meta_info_path, config)"
        ) from error
    from .config import check_config_class  # noqa: PLC0415

    try:
        check_config_class(config_cls)
    except (NameError, KeyError) as error:
        raise TypeError(
            f"Unresolved configuration annotations for {config_cls.__name__}"
        ) from error
    registration = Registration(config_cls, entrypoint)
    with _registry_lock:
        existing = _registry.get(name)
        if existing is not None and (
            existing.config_cls is not config_cls
            or existing.entrypoint is not entrypoint
        ):
            raise ValueError(f"Schedule builder {name!r} is already registered")
        _registry[name] = registration


def lookup(name: str) -> Registration:
    if not isinstance(name, str):
        raise TypeError("Schedule builder name must be a string")
    with _registry_lock:
        if name not in _registry:
            plugins = entry_points(group="ydt.pp_schedule_builders", name=name)
            if len(plugins) > 1:
                raise ValueError(f"Multiple installed schedule builders named {name!r}")
            for plugin in plugins:
                previous = _registry.copy()
                try:
                    plugin.load()()
                    if name not in _registry:
                        raise ValueError(f"Plugin did not register {name!r}")
                except Exception as error:
                    _registry.clear()
                    _registry.update(previous)
                    raise RuntimeError(
                        f"Failed to register schedule plugin {plugin.name!r} ({plugin.value})"
                    ) from error
        try:
            return _registry[name]
        except KeyError as error:
            raise ValueError(
                f"Unknown schedule builder {name!r}; registered: {', '.join(sorted(_registry))}"
            ) from error
