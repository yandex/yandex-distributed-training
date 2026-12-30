# Copyright (c) 2026, Tri Dao.
# Replaced global Tensor patches with explicit functions. See ../licenses/NOTICE.md.
# ruff: noqa: D202, I001
# mypy: disable-error-code="attr-defined,no-any-return,no-untyped-def"
# fmt: off

from typing import Any
import cutlass
import cutlass.cute as cute
import cutlass.cute.tensor as _cute_tensor
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm


def _is_full_slice(idx: Any) -> bool:
    return isinstance(idx, slice) and idx.start is None and idx.stop is None and idx.step is None


def _index_uses_ellipsis(idx: Any) -> bool:
    if idx is Ellipsis:
        return True
    if isinstance(idx, tuple):
        return any(_index_uses_ellipsis(item) for item in idx)
    return False


def _shape_rank(shape: Any, idx: Any = None) -> int:
    if shape is None:
        suffix = f" in {idx!r}" if idx is not None else ""
        raise ValueError(f"tensor shape is required to expand ellipsis{suffix}")
    return _cute_tensor.rank(shape)


def _shape_mode(shape: Any, mode: int) -> Any:
    if isinstance(shape, tuple) and mode < len(shape):
        return shape[mode]
    return None


def _canonicalize_cute_tensor_index(idx: Any, tensor_shape: Any = None) -> Any:
    """Convert Python indexing sugar to CuTe's coordinate convention.

    ``:`` becomes ``None`` (CuTe's full-mode/underscore marker) and ``...`` expands
    within the current hierarchy level using ``tensor_shape``. Other slices like
    ``1:4`` are intentionally rejected because CuTe tensor slicing only supports
    keeping an entire mode or selecting a single coordinate.
    """
    if idx is Ellipsis:
        return (None,) * _shape_rank(tensor_shape, idx)
    if _is_full_slice(idx):
        return None
    if isinstance(idx, slice):
        raise ValueError(f"CuTe Tensor indexing only supports full slices ':', got {idx!r}")
    if not isinstance(idx, tuple):
        return idx

    ellipsis_count = sum(item is Ellipsis for item in idx)
    if ellipsis_count > 1:
        raise ValueError("CuTe Tensor indexing supports at most one ellipsis per tuple level")

    explicit_modes = len(idx) - ellipsis_count
    fill_modes = 0
    if ellipsis_count:
        tensor_rank = _shape_rank(tensor_shape, idx)
        fill_modes = tensor_rank - explicit_modes
        if fill_modes < 0:
            raise ValueError(f"ellipsis cannot expand index {idx!r} for rank-{tensor_rank} CuTe Tensor mode")

    result: list[Any] = []
    mode = 0
    for item in idx:
        if item is Ellipsis:
            result.extend([None] * fill_modes)
            mode += fill_modes
        else:
            result.append(_canonicalize_cute_tensor_index(item, _shape_mode(tensor_shape, mode)))
            mode += 1
    return tuple(result)


@dsl_user_op
def _black_box_b32(x: cutlass.Int32, *, loc: Any = None, ip: Any = None) -> cutlass.Int32:
    """Opaque identity for packed registers.

    The empty asm emits no PTX instruction.  The tied input constraint (``0``) makes the
    output use the same register class/value as the input, while still creating an SSA boundary.
    """

    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(x).ir_value(loc=loc, ip=ip)],
            "",
            "=r,0",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@cute.jit
def _to_f16_materialized(src: Any, dtype: Any) -> Any:
    assert src.element_type is cutlass.Float32, "src must be Float32"
    assert dtype in (cutlass.BFloat16, cutlass.Float16), "dtype must be BFloat16 or Float16"
    assert cute.size(src.shape) % 2 == 0, "src must have an even number of elements"

    # Why this exists: plain Tensor.to lowers f32 -> f16/bf16 as a vector truncation.
    # In some kernels the converted fragment has multiple consumers (e.g. STSM and RS WGMMA
    # in SM90 FlashAttention backward).  Leaving the truncation as a high-level vector value
    # lets later codegen rematerialize it for each consumer, producing extra packed converts
    # and a worse WGMMA schedule.  Storing the .to result, viewing the f16/bf16 pairs as i32,
    # then passing each packed lane through an empty tied-operand asm creates an opaque SSA
    # boundary.  The asm emits no PTX instruction, but it forces one materialized packed value
    # that downstream users share.
    tmp = cute.make_rmem_tensor_like(src, dtype)
    tmp.store(src.load().to(dtype))
    dst = cute.make_rmem_tensor_like(src, dtype)
    tmp_i32 = cute.recast_tensor(tmp, cutlass.Int32)
    dst_i32 = cute.recast_tensor(dst, cutlass.Int32)
    assert cute.size(dst_i32.shape) * 2 == cute.size(src.shape)
    for i in cutlass.range(cute.size(dst_i32), unroll_full=True):
        dst_i32[i] = _black_box_b32(tmp_i32[i])
    return dst


@dsl_user_op
def getitem(tensor, index, *, loc=None, ip=None):
    if isinstance(tensor, (_cute_tensor._Tensor, _cute_tensor.TensorSSA)):
        return tensor.__getitem__(_canonicalize_cute_tensor_index(index, tensor.shape), loc=loc, ip=ip)
    return tensor[index]


@dsl_user_op
def setitem(tensor, index, value, *, loc=None, ip=None):
    if isinstance(tensor, _cute_tensor._Tensor):
        tensor.__setitem__(_canonicalize_cute_tensor_index(index, tensor.shape), value, loc=loc, ip=ip)
    else:
        tensor[index] = value


@dsl_user_op
def to(tensor, dtype, *, force_materialize=False, loc=None, ip=None):
    if isinstance(tensor, _cute_tensor._Tensor):
        if tensor.memspace != cute.AddressSpace.rmem:
            raise ValueError('Materializing conversion requires an rmem tensor')
        if force_materialize:
            return _to_f16_materialized(tensor, dtype)
        result = cute.make_rmem_tensor_like(tensor, dtype, loc=loc, ip=ip)
        result.store(tensor.load(loc=loc, ip=ip).to(dtype, loc=loc, ip=ip), loc=loc, ip=ip)
        return result
    return tensor.to(dtype, loc=loc, ip=ip)


@dsl_user_op
def clone(tensor, *, loc=None, ip=None):
    if not isinstance(tensor, _cute_tensor._Tensor):
        return tensor.clone()
    result = cute.make_rmem_tensor_like(tensor, loc=loc, ip=ip)
    cute.autovec_copy(tensor, result, loc=loc, ip=ip)
    return result


@dsl_user_op
def contiguous(tensor, *, loc=None, ip=None):
    if not isinstance(tensor, _cute_tensor._Tensor):
        return tensor.contiguous()
    result = cute.make_rmem_tensor(tensor.shape, tensor.element_type, loc=loc, ip=ip)
    cute.autovec_copy(tensor, result, loc=loc, ip=ip)
    return result
