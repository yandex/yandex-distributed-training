# mypy: disable-error-code="override"
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from torch.distributed._functional_collectives import (
    RANK_TYPES,
    wait_tensor,
)
from torch.distributed._functional_collectives import (
    all_gather_tensor as _all_gather_tensor,
)
from torch.distributed._functional_collectives import (
    reduce_scatter_tensor as _reduce_scatter_tensor,
)

from .quantization.blockwise import dequant, quant

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

ACTIVATION_QUANT_SIZE = (1, 128)
WEIGHT_QUANT_SIZE = (128, 128)

_META_DATA_OPS = frozenset(
    {
        torch.ops.aten.sym_size.default,
        torch.ops.aten.sym_stride.default,
        torch.ops.aten.sym_numel.default,
    }
)


class FP8BlockwiseTensor(torch.Tensor):
    """Tensor wrapper that stores blockwise-FP8 payload but exposes grad dtype.

    Storage is split across:
    - ``_data``: quantized FP8 values
    - ``_scale``: per-block scales

    The wrapper metadata ``dtype`` is intentionally set to ``grad_dtype`` rather
    than ``_data.dtype`` so autograd flows in the requested precision while the
    forward payload remains quantized.
    """

    @staticmethod
    def __new__(
        cls: type[FP8BlockwiseTensor],
        data: torch.Tensor,
        scale: torch.Tensor,
        quant_block_size: tuple[int, int],
        grad_dtype: torch.dtype | None,
        **kwargs: Any,
    ) -> FP8BlockwiseTensor:
        """Build a wrapper whose public tensor metadata uses ``grad_dtype``.

        ``_make_wrapper_subclass`` defines the metadata seen by PyTorch.
        We set ``dtype`` to ``grad_dtype`` (or ``data.dtype`` by default) to
        decouple autograd-visible dtype from quantized storage dtype.
        """
        assert data.dtype == torch.float8_e4m3fn

        assert grad_dtype is None or grad_dtype in {
            torch.bfloat16,
            torch.float16,
            torch.float32,
        }, f"{grad_dtype=}"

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
        *,
        quant_block_size: tuple[int, int],
        grad_dtype: torch.dtype | None,
    ):
        self._data = data
        self._scale = scale
        self._quant_block_size = quant_block_size
        self._grad_dtype = grad_dtype

    @classmethod
    def __torch_dispatch__(  # noqa: PLR0911
        cls: type[FP8BlockwiseTensor],
        func: Any,
        types: Iterable[type],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if kwargs is None:
            kwargs = {}

        self = args[0]

        if func in _META_DATA_OPS:
            return func(self._data, *args[1:], **kwargs)

        match func:
            case torch.ops.aten.detach.default | torch.ops.aten.clone.default:
                return FP8BlockwiseTensor(
                    data=func(self._data, *args[1:], **kwargs),
                    scale=func(self._scale, *args[1:], **kwargs),
                    quant_block_size=self._quant_block_size,
                    grad_dtype=self._grad_dtype,
                )
            case torch.ops.aten.transpose.int:
                assert self._quant_block_size[0] == self._quant_block_size[1]
                ndim = self._data.ndim
                a, b = (x + ndim if x < 0 else x for x in args[1:])
                assert a == ndim - 2 and b == ndim - 1
                return FP8BlockwiseTensor(
                    data=func(self._data, *args[1:], **kwargs),
                    scale=func(self._scale, *args[1:], **kwargs),
                    quant_block_size=self._quant_block_size,
                    grad_dtype=self._grad_dtype,
                )
            case torch.ops.aten._to_copy.default:
                data_kwargs = kwargs
                scale_kwargs = kwargs.copy()
                data_kwargs["dtype"] = torch.float8_e4m3fn
                scale_kwargs["dtype"] = torch.float32
                return FP8BlockwiseTensor(
                    data=func(self._data, *args[1:], **data_kwargs),
                    scale=func(self._scale, *args[1:], **scale_kwargs),
                    quant_block_size=self._quant_block_size,
                    grad_dtype=self._grad_dtype,
                )
            case torch.ops.aten.view.default:
                # this is needed for DTensor.to_local, because it calls local_tensor.view_as(local_tensor)
                tensor, shape = args
                assert tensor.shape == tuple(shape)
                return FP8BlockwiseTensor(
                    data=self._data,
                    scale=self._scale,
                    quant_block_size=self._quant_block_size,
                    grad_dtype=self._grad_dtype,
                )
            case torch.ops.aten.randn_like.default:
                data_mat = torch.randn(
                    self._data.shape, device=self._data.device, dtype=self.dtype
                )
                return ToFp8.apply(data_mat, self._quant_block_size)  # type: ignore[no-untyped-call]
            case torch.ops.aten.normal_.default:
                data_mat = torch.randn(
                    self._data.shape, device=self._data.device, dtype=self.dtype
                )
                fp8_materialized = ToFp8.apply(data_mat, self._quant_block_size)  # type: ignore[no-untyped-call]
                self._data.copy_(fp8_materialized._data)
                self._scale.copy_(fp8_materialized._scale)
                return self
        raise NotImplementedError(
            f"FP8BlockwiseTensor dispatch: {func} not implemented"
        )

    @classmethod
    def to_activations(cls, x: torch.Tensor) -> FP8BlockwiseTensor:
        return ToFp8.apply(x, ACTIVATION_QUANT_SIZE)  # type: ignore

    @classmethod
    def to_weights(cls, x: torch.Tensor) -> FP8BlockwiseTensor:
        return ToFp8.apply(x, WEIGHT_QUANT_SIZE)  # type: ignore

    @classmethod
    def from_float(
        cls,
        x: torch.Tensor,
        *,
        quant_block_size: tuple[int, int],
    ) -> FP8BlockwiseTensor:
        return ToFp8.apply(x, quant_block_size)  # type: ignore

    def to_dtype(self, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return ToDtype.apply(self, dtype)  # type: ignore

    def __repr__(self) -> str:
        return f"FP8BlockwiseTensor(data={self._data}, scale={self._scale}, quant_block_size={self._quant_block_size}, grad_dtype={self._grad_dtype})"


type Ctx = torch.autograd.function.FunctionCtx


class ToDtype(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Ctx, x: FP8BlockwiseTensor, dtype: torch.dtype) -> torch.Tensor:
        return dequant(x._data, x._scale, x._quant_block_size, dtype=dtype)

    @staticmethod
    def backward(ctx: Ctx, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grad, None


class ToFp8(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Ctx, x: torch.Tensor, quant_block_size: tuple[int, int]
    ) -> FP8BlockwiseTensor:
        data, scale = quant(x, quant_block_size)
        ctx.dtype = x.dtype  # type: ignore[attr-defined]

        return FP8BlockwiseTensor(
            data=data,
            scale=scale,
            quant_block_size=quant_block_size,
            grad_dtype=x.dtype,
        )

    @staticmethod
    def backward(ctx: Ctx, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        assert grad.dtype == ctx.dtype  # type: ignore[attr-defined]
        return grad, None


class PassGradThrough[ForwardOutput](torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Ctx,
        x: FP8BlockwiseTensor,
        forward_fn: Callable[[Ctx, FP8BlockwiseTensor], ForwardOutput],
        backward_fn: Callable[[Ctx, *tuple[Any, ...]], Any],
    ) -> ForwardOutput:
        ctx.backward_fn = backward_fn  # type: ignore[attr-defined]
        return forward_fn(ctx, x)

    @staticmethod
    def backward(ctx: Ctx, *grads: Any) -> tuple[Any, None, None]:
        return ctx.backward_fn(ctx, *grads), None, None  # type: ignore[attr-defined]


class AllGatherFp8TensorAutograd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Ctx,
        x: FP8BlockwiseTensor,
        gather_dim: int,
        group: RANK_TYPES,
        wait: bool,
    ) -> FP8BlockwiseTensor:
        ctx.gather_dim = gather_dim  # type: ignore[attr-defined]
        ctx.group = group  # type: ignore[attr-defined]

        data = _all_gather_tensor(x._data, gather_dim, group)
        scale = _all_gather_tensor(x._scale, gather_dim, group)

        if wait and not torch.compiler.is_compiling():
            data = wait_tensor(data)  # type: ignore[no-untyped-call]
            scale = wait_tensor(scale)  # type: ignore[no-untyped-call]

        return FP8BlockwiseTensor(
            data=data,
            scale=scale,
            quant_block_size=x._quant_block_size,
            grad_dtype=x._grad_dtype,
        )

    @staticmethod
    def backward(ctx: Ctx, grad: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        out = _reduce_scatter_tensor(
            grad.contiguous(),
            "sum",
            ctx.gather_dim,  # type: ignore[attr-defined]
            ctx.group,  # type: ignore[attr-defined]
        )
        if not torch.compiler.is_compiling():
            out = wait_tensor(out)  # type: ignore[no-untyped-call]
        return out, None, None, None


class WaitFp8Tensor(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Ctx, x: FP8BlockwiseTensor) -> FP8BlockwiseTensor:
        if torch.compiler.is_compiling():
            return x

        return FP8BlockwiseTensor(
            data=wait_tensor(x._data),  # type: ignore[no-untyped-call]
            scale=wait_tensor(x._scale),  # type: ignore[no-untyped-call]
            quant_block_size=x._quant_block_size,
            grad_dtype=x._grad_dtype,
        )

    @staticmethod
    def backward(ctx: Ctx, grad: torch.Tensor) -> torch.Tensor:
        return grad


def all_gather_tensor_autograd(
    x: FP8BlockwiseTensor,
    gather_dim: int,
    group: RANK_TYPES,
    *,
    wait: bool = True,
) -> FP8BlockwiseTensor:
    return AllGatherFp8TensorAutograd.apply(x, gather_dim, group, wait)  # type: ignore


def wait_fp8_tensor(x: FP8BlockwiseTensor) -> FP8BlockwiseTensor:
    return WaitFp8Tensor.apply(x)  # type: ignore
