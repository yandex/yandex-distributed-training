# Copyright (c) 2025, Tri Dao.
# Extracted the JIT argument protocols without the FFI converter patch. See ../licenses/NOTICE.md.
# ruff: noqa: B905, I001, PLC0415
# mypy: disable-error-code="attr-defined,no-untyped-call,no-untyped-def"
# fmt: off

from dataclasses import dataclass, fields
import cutlass
from cutlass.cutlass_dsl import NumericMeta

StaticTypes = (cutlass.Constexpr, NumericMeta, int, bool, str, float, type(None))


def _partition_fields(obj):
    """Split dataclass fields into (constexpr_dict, non_constexpr_dict) by type."""
    all_fields = {field.name: getattr(obj, field.name) for field in fields(obj)}
    constexpr = {n: f for n, f in all_fields.items() if isinstance(f, StaticTypes)}
    non_constexpr = {n: f for n, f in all_fields.items() if not isinstance(f, StaticTypes)}
    return constexpr, non_constexpr


def _new_from_mlir_values(self, values):
    constexpr_fields, non_constexpr_fields = _partition_fields(self)
    for (name, field), n_items in zip(non_constexpr_fields.items(), self._values_pos):
        non_constexpr_fields[name] = cutlass.new_from_mlir_values(field, values[:n_items])
        values = values[n_items:]
    return self.__class__(**non_constexpr_fields, **constexpr_fields)


def _namedtuple_new_from_mlir_values(self, values):
    """Generic __new_from_mlir_values__ for NamedTuples.

    Applied to NamedTuple classes via the ``@mlir_namedtuple`` decorator.

    Fields that are None or Constexpr (StaticTypes) are preserved from ``self`` (the compile-time
    template). Only non-static fields consume MLIR values. Multi-value fields (e.g. cute.Tensor)
    consume the correct number of values via ``cutlass.new_from_mlir_values``.

    Constexpr fields (annotated ``cutlass.Constexpr[T]``) are baked into the compiled kernel via
    a converter patch (see above). At call time, pass None for these fields.
    """
    from cutlass.base_dsl.typing import get_mlir_types

    values = list(values)
    new_fields = []
    for field_val in self:
        if field_val is None or isinstance(field_val, StaticTypes):
            new_fields.append(field_val)
        else:
            n_items = len(get_mlir_types(field_val))
            new_fields.append(cutlass.new_from_mlir_values(field_val, values[:n_items]))
            values = values[n_items:]
    return self.__class__(*new_fields)


def _namedtuple_dynamic_fields(self):
    """Yield fields that are represented by MLIR/runtime values.

    Keep this in sync with ``_namedtuple_new_from_mlir_values``: fields that
    are ``None`` or plain Python compile-time constants are preserved from the
    compile-time template and do not consume MLIR block arguments.
    """
    for field_val in self:
        if field_val is None or isinstance(field_val, StaticTypes):
            continue
        yield field_val


def _namedtuple_c_pointers(self):
    """Generic ``JitArgument.__c_pointers__`` for ``@mlir_namedtuple`` classes."""
    from cutlass.base_dsl.typing import get_c_pointers

    ptrs = []
    for field_val in _namedtuple_dynamic_fields(self):
        ptrs.extend(get_c_pointers(field_val))
    return ptrs


def _namedtuple_get_mlir_types(self):
    """Generic ``JitArgument.__get_mlir_types__`` for ``@mlir_namedtuple`` classes."""
    from cutlass.base_dsl.typing import get_mlir_types

    types = []
    for field_val in _namedtuple_dynamic_fields(self):
        types.extend(get_mlir_types(field_val))
    return types


def mlir_namedtuple(cls):
    """Decorator that makes a NamedTuple usable as a CuTe JIT argument.

    Adds the full ``JitArgument`` protocol.  This matters even when a concrete
    instance has no dynamic fields: newer CuTe DSL versions warn for non-
    constexpr compile-only arguments that flatten to zero MLIR values unless
    they explicitly implement the protocol.

    Usage::

        @mlir_namedtuple
        class MyArgs(NamedTuple):
            tensor_arg: cute.Tensor
            const_arg: cutlass.Constexpr[int] = 0
    """
    cls.__c_pointers__ = _namedtuple_c_pointers
    cls.__get_mlir_types__ = _namedtuple_get_mlir_types
    cls.__new_from_mlir_values__ = _namedtuple_new_from_mlir_values
    return cls


@dataclass
class ParamsBase:
    def __extract_mlir_values__(self):
        _, non_constexpr_fields = _partition_fields(self)
        values, self._values_pos = [], []
        for obj in non_constexpr_fields.values():
            obj_values = cutlass.extract_mlir_values(obj)
            values += obj_values
            self._values_pos.append(len(obj_values))
        return values

    __new_from_mlir_values__ = _new_from_mlir_values
