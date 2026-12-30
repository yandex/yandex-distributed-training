"""Local conversion of registry-selected configuration classes."""

from __future__ import annotations

import math
import types
from dataclasses import fields, is_dataclass
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

import attrs
import cattrs

from ydt_core.experimental.distributed.pipeline_parallel.configuration import (
    ScheduleBuilderConfig,
)

from .registry import lookup

# Compatibility name for callers of the initial registered-builder API.
ScheduleConfig = ScheduleBuilderConfig


def _fields(cls: type[Any]) -> dict[str, Any]:
    annotations = get_type_hints(cls)
    declared = attrs.fields(cls) if attrs.has(cls) else fields(cls)
    return {field.name: annotations[field.name] for field in declared if field.init}


def _is_config(cls: Any) -> bool:
    return isinstance(cls, type) and (attrs.has(cls) or is_dataclass(cls))


def _is_union(annotation: Any) -> bool:
    return get_origin(annotation) in (Union, types.UnionType)


def check_config_class(
    cls: type[Any], *, path: str = "config", seen: set[Any] | None = None
) -> None:
    """Reject field types that the local converter cannot handle predictably."""
    seen = set() if seen is None else seen
    if cls in seen:
        return
    seen.add(cls)
    for name, annotation in _fields(cls).items():
        _check_annotation(annotation, f"{path}.{name}", seen)


def _check_annotation(annotation: Any, path: str, seen: set[Any]) -> None:
    if annotation in (str, bool, int, float, type(None)):
        return
    if _is_config(annotation):
        check_config_class(annotation, path=path, seen=seen)
        return
    origin, arguments = get_origin(annotation), get_args(annotation)
    if (
        origin is Literal
        and arguments
        and all(
            type(value) in (str, bool, int, float, type(None)) for value in arguments
        )
    ):
        return
    if _is_union(annotation):
        non_null = tuple(item for item in arguments if item is not type(None))
        optional = len(non_null) == 1 and type(None) in arguments
        auto_number = set(non_null) in (
            {int, Literal["auto"]},
            {float, Literal["auto"]},
        )
        if not (optional or auto_number):
            raise TypeError(
                f"{path}: supported unions are Optional and a number with Literal['auto']"
            )
    if _is_union(annotation) or origin in (list, tuple, dict):
        if not arguments:
            raise TypeError(f"{path}: container annotations must specify element types")
        for item in arguments:
            if item is not Ellipsis:
                _check_annotation(item, path, seen)
        return
    raise TypeError(f"{path}: unsupported configuration field type {annotation!r}")


def _validate(value: Any, annotation: Any, path: str, *, raw: bool) -> None:  # noqa: PLR0912
    if _is_union(annotation):
        for choice in get_args(annotation):
            try:
                _validate(value, choice, path, raw=raw)
            except (TypeError, ValueError):
                continue
            return
        raise TypeError(f"{path}: value does not match {annotation!r}")
    origin, arguments = get_origin(annotation), get_args(annotation)
    if origin is Literal:
        if not any(
            type(value) is type(option) and value == option for option in arguments
        ):
            raise ValueError(f"{path}: expected one of {arguments!r}")
    elif annotation in (str, bool, int, float, type(None)):
        accepted_types = (float, int) if annotation is float else (annotation,)
        if type(value) not in accepted_types:
            raise TypeError(f"{path}: expected {annotation.__name__}")
        if annotation is float and not math.isfinite(value):
            raise ValueError(f"{path}: expected a finite number")
    elif _is_config(annotation):
        declared = _fields(annotation)
        if raw:
            if not isinstance(value, dict):
                raise TypeError(f"{path}: expected a configuration mapping")
            extras = value.keys() - declared.keys()
            if extras:
                raise ValueError(f"{path}: unknown fields {sorted(extras)}")
            items = list(value.items())
        else:
            if type(value) is not annotation:
                raise TypeError(f"{path}: expected {annotation.__name__}")
            items = [(name, getattr(value, name)) for name in declared]
            if attrs.has(annotation):
                attrs.validate(value)
        for name, item in items:
            _validate(item, declared[name], f"{path}.{name}", raw=raw)
    elif origin in (list, tuple):
        accepted = (list, tuple) if raw and origin is tuple else (origin,)
        if type(value) not in accepted:
            raise TypeError(f"{path}: expected {origin.__name__}")
        variable = origin is list or arguments[-1] is Ellipsis
        if not variable and len(value) != len(arguments):
            raise ValueError(f"{path}: incorrect tuple length")
        for index, item in enumerate(value):
            element_type = arguments[0] if variable else arguments[index]
            _validate(item, element_type, f"{path}[{index}]", raw=raw)
    elif origin is dict:
        if type(value) is not dict:
            raise TypeError(f"{path}: expected dict")
        for key, item in value.items():
            _validate(key, arguments[0], f"{path}.key", raw=raw)
            _validate(item, arguments[1], f"{path}[{key!r}]", raw=raw)
    else:
        raise TypeError(f"{path}: unsupported field type {annotation!r}")


_converter = cattrs.Converter(forbid_extra_keys=True, detailed_validation=False)


def _structure_union(value: Any, annotation: Any) -> Any:
    for choice in get_args(annotation):
        try:
            _validate(value, choice, "config", raw=True)
        except (TypeError, ValueError):
            continue
        return _converter.structure(value, choice)
    raise TypeError(f"Value does not match configuration union {annotation!r}")


_converter.register_structure_hook(type(None), lambda value, _: value)
_converter.register_structure_hook_func(_is_union, _structure_union)


def validate_config(config: ScheduleConfig) -> None:
    """Validate direct Python configurations without reconstructing their objects."""
    registration = lookup(config.type)
    if type(config.config) is not registration.config_cls:
        raise TypeError(f"{config.type!r} requires {registration.config_cls.__name__}")
    _validate(config.config, registration.config_cls, "config", raw=False)


def structure_schedule_config(raw: dict[str, Any]) -> ScheduleConfig:
    """Resolve an explicitly registered type and structure a YAML/JSON mapping."""
    if not isinstance(raw, dict) or set(raw) != {"type", "config"}:
        raise ValueError("Schedule configuration requires exactly type and config")
    if not isinstance(raw["type"], str):
        raise TypeError("Schedule configuration type must be a string")
    registration = lookup(raw["type"])
    _validate(raw["config"], registration.config_cls, "config", raw=True)
    result = ScheduleConfig(
        raw["type"], _converter.structure(raw["config"], registration.config_cls)
    )
    return result


def unstructure_schedule_config(config: ScheduleConfig) -> dict[str, Any]:
    """Serialize the envelope using its registered class, retaining default values."""
    validate_config(config)
    return {"type": config.type, "config": _converter.unstructure(config.config)}
