# Copyright (c) 2025, Wentao Guo, Mayank Mishra, Xinle Cheng, Ion Stoica, Tri Dao
# Modified by YANDEX LLC.
# ruff: noqa: I001, TID252
# mypy: ignore-errors
# fmt: off

"""Blockwise FP8 storage for Sonic's local and expert-parallel tensor APIs.

The exposed dtype tracks the dense gradient precision; payloads and scales
remain quantized. `from_weight_payload` reuses externally gathered storage.
"""

from __future__ import annotations

from typing import Any

import torch

from ydt_core.fp8.transpose import transpose_contiguous
from ..kernels.gemm_blockscaled import (
    quantize_act,
    quantize_weight_sm90,
)

ACTIVATION_QUANT_SIZE = (1, 128)
WEIGHT_QUANT_SIZE = (128, 128)
_META_DATA_OPS = frozenset(
    {
        torch.ops.aten.sym_size.default,
        torch.ops.aten.sym_stride.default,
        torch.ops.aten.sym_numel.default,
    }
)
_GRAD_DTYPES = {torch.bfloat16, torch.float16, torch.float32}


def _quant(x: torch.Tensor, quant_block_size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `x` with the SM90 quantizer matching `quant_block_size`."""
    if quant_block_size == ACTIVATION_QUANT_SIZE:
        return quantize_act(x)
    if quant_block_size == WEIGHT_QUANT_SIZE:
        return quantize_weight_sm90(x)
    raise ValueError(f"unsupported quant_block_size {quant_block_size}")


@torch.compile(dynamic=False)
def transpose_weight_qsc(data: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Square quantization blocks let backward transpose the stored weights and scales independently."""
    return transpose_contiguous(data), transpose_contiguous(scale)


def _dequant_weight(data: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Dequantize a 128x128 blockwise weight payload."""
    return (data.float() * scale.float().repeat_interleave(128, dim=-2).repeat_interleave(128, dim=-1)).to(dtype)


class FP8BlockwiseTensor(torch.Tensor):
    """Tensor wrapper storing a blockwise-FP8 payload but exposing `grad_dtype`.

    Storage splits across ``_data`` (quantized fp8 values) and ``_scale`` (per-block
    f32 scales). The wrapper's public ``dtype`` is ``grad_dtype`` (not ``_data.dtype``)
    so autograd flows in the requested precision while the forward payload stays
    quantized.
    """

    _data: torch.Tensor
    _scale: torch.Tensor
    _quant_block_size: tuple[int, int]
    _grad_dtype: torch.dtype | None
    _symmetric_memory_lease: object | None = None

    @staticmethod
    def __new__(
        cls: type[FP8BlockwiseTensor],
        data: torch.Tensor,
        scale: torch.Tensor,
        quant_block_size: tuple[int, int],
        grad_dtype: torch.dtype | None,
        **kwargs: Any,
    ) -> FP8BlockwiseTensor:
        assert data.dtype == torch.float8_e4m3fn
        assert grad_dtype is None or grad_dtype in _GRAD_DTYPES, f"grad_dtype={grad_dtype!r}"
        return torch.Tensor._make_wrapper_subclass(
            cls,
            data.size(),
            strides=data.stride(),
            storage_offset=data.storage_offset(),
            dtype=grad_dtype if grad_dtype is not None else data.dtype,
            layout=data.layout,
            requires_grad=data.requires_grad,
            device=data.device,
            **kwargs,
        )

    def __init__(
        self,
        data: torch.Tensor,
        scale: torch.Tensor,
        quant_block_size: tuple[int, int],
        grad_dtype: torch.dtype | None,
    ) -> None:
        self._data = data
        self._scale = scale
        self._quant_block_size = quant_block_size
        self._grad_dtype = grad_dtype

    @classmethod
    def __torch_dispatch__(
        cls: type[FP8BlockwiseTensor],
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if kwargs is None:
            kwargs = {}
        self = args[0]
        if func in _META_DATA_OPS:
            return func(self._data, *args[1:], **kwargs)
        match func:
            case torch.ops.aten.clone.default:
                return FP8BlockwiseTensor(
                    func(self._data, *args[1:], **kwargs),
                    func(self._scale, *args[1:], **kwargs),
                    self._quant_block_size,
                    self._grad_dtype,
                )
            case torch.ops.aten.detach.default:
                return self._alias(self._data.detach(), self._scale.detach())
            case torch.ops.aten._to_copy.default:
                data_kwargs = dict(kwargs)
                scale_kwargs = dict(kwargs)
                data_kwargs["dtype"] = torch.float8_e4m3fn
                scale_kwargs["dtype"] = torch.float32
                return FP8BlockwiseTensor(
                    func(self._data, *args[1:], **data_kwargs),
                    func(self._scale, *args[1:], **scale_kwargs),
                    self._quant_block_size,
                    self._grad_dtype,
                )
            case torch.ops.aten.transpose.int:
                assert (
                    self._quant_block_size[0] == self._quant_block_size[1]
                ), "transpose only supported for square quant blocks (weights)"
                ndim = self._data.ndim
                a, b = (x + ndim if x < 0 else x for x in args[1:])
                assert a == ndim - 2 and b == ndim - 1
                return self._alias(self._data.transpose(a, b), self._scale.transpose(a, b))
            case torch.ops.aten.view.default:
                tensor, shape = args
                assert tuple(tensor.shape) == tuple(shape)
                return self._alias(self._data, self._scale)
        raise NotImplementedError(f"FP8BlockwiseTensor dispatch: {func} not implemented")

    def _alias(self, data: torch.Tensor, scale: torch.Tensor) -> FP8BlockwiseTensor:
        alias = FP8BlockwiseTensor(data, scale, self._quant_block_size, self._grad_dtype)
        # A detached saved tensor can outlive the wrapper returned by dispatch.
        alias._symmetric_memory_lease = self._symmetric_memory_lease
        return alias

    @classmethod
    def to_activations(cls, x: torch.Tensor) -> FP8BlockwiseTensor:
        """Quantize an activation (1x128 K-blocks), straight-through differentiable."""
        return _ToFp8.apply(x, ACTIVATION_QUANT_SIZE)

    @classmethod
    def to_weights(cls, x: torch.Tensor) -> FP8BlockwiseTensor:
        """Quantize a weight (128x128 blocks), straight-through differentiable."""
        return _ToFp8.apply(x, WEIGHT_QUANT_SIZE)

    @classmethod
    def from_float(cls, x: torch.Tensor, *, quant_block_size: tuple[int, int]) -> FP8BlockwiseTensor:
        return _ToFp8.apply(x, quant_block_size)

    def to_dtype(self, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        """Dequantize back to a dense tensor (straight-through differentiable)."""
        return _ToDtype.apply(self, dtype)

    def __repr__(self) -> str:
        return f"FP8BlockwiseTensor(shape={tuple(self.shape)}, quant_block_size={self._quant_block_size}, grad_dtype={self._grad_dtype})"


_Ctx = torch.autograd.function.FunctionCtx


class _ToFp8(torch.autograd.Function):
    @staticmethod
    def forward(ctx: _Ctx, x: torch.Tensor, quant_block_size: tuple[int, int]) -> FP8BlockwiseTensor:
        data, scale = _quant(x, quant_block_size)
        ctx.dtype = x.dtype
        return FP8BlockwiseTensor(data, scale, quant_block_size, x.dtype)

    @staticmethod
    def backward(ctx: _Ctx, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        assert grad.dtype == ctx.dtype
        return (grad, None)


class _ToDtype(torch.autograd.Function):
    @staticmethod
    def forward(ctx: _Ctx, x: FP8BlockwiseTensor, dtype: torch.dtype) -> torch.Tensor:
        if x._quant_block_size == WEIGHT_QUANT_SIZE:
            return _dequant_weight(x._data, x._scale, dtype)
        assert x._quant_block_size == ACTIVATION_QUANT_SIZE
        return (x._data.float() * x._scale.float().repeat_interleave(x._quant_block_size[1], dim=-1)).to(dtype)

    @staticmethod
    def backward(ctx: _Ctx, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        return (grad, None)


class _WeightPayload(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight: torch.Tensor, data: torch.Tensor, scale: torch.Tensor):
        return FP8BlockwiseTensor(data, scale, WEIGHT_QUANT_SIZE, weight.dtype)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        return grad, None, None


def from_weight_payload(
    weight: torch.Tensor,
    data: torch.Tensor,
    scale: torch.Tensor,
) -> FP8BlockwiseTensor:
    """Reuse quantized storage while preserving the master-weight gradient edge."""
    return _WeightPayload.apply(weight, data, scale)
