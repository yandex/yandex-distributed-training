"""Small-stream TileLang predictor with FP32 normalization and derivatives."""
# ruff: noqa: PLC0415, PLR2004

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch

from . import autocast

if TYPE_CHECKING:
    from collections.abc import Callable


def is_supported(streams: torch.Tensor, weight: torch.Tensor) -> bool:
    """The Tensor Core path must not quantize genuinely FP32 parameters."""
    return (
        streams.is_cuda
        and streams.dtype == weight.dtype == torch.bfloat16
        and streams.ndim == 3
        and streams.shape[0] > 0
        and streams.shape[1] in (2, 4)
        and streams.shape[2] % 128 == 0
        and weight.shape
        == (
            streams.shape[1] * (streams.shape[1] + 2),
            streams.shape[1] * streams.shape[2],
        )
    )


def can_fuse_read(streams: torch.Tensor, weight: torch.Tensor) -> bool:
    return is_supported(streams, weight)


def _aligned_weight(weight: torch.Tensor) -> torch.Tensor:
    # YaFSDP's contiguous parameter views may be unaligned for 16-byte loads.
    # Keep this inside custom ops so compilation cannot remove the copy.
    weight = weight.contiguous()
    if weight.data_ptr() % 16:
        weight = weight.clone(memory_format=torch.contiguous_format)
    return weight


@torch.library.custom_op("ydt::mhc_predictor_fwd", mutates_args=())
def _project_fwd(
    streams: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    from .predictor_cuda import mhc_predictor_fwd_cuda

    # Explicit outputs avoid TileLang's dynamic-shape resolution on every launch.
    projection = streams.new_empty(
        (streams.shape[0], weight.shape[0]), dtype=torch.float32
    )
    rstd = streams.new_empty((streams.shape[0], 1), dtype=torch.float32)
    mhc_predictor_fwd_cuda(
        streams.flatten(1),
        _aligned_weight(weight),
        projection,
        rstd,
        eps,
        coefficient_block=16 if streams.shape[1] == 2 else 32,
    )
    return projection, rstd


@_project_fwd.register_fake
def _project_fwd_fake(
    streams: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        streams.new_empty((streams.shape[0], weight.shape[0]), dtype=torch.float32),
        streams.new_empty((streams.shape[0], 1), dtype=torch.float32),
    )


@torch.library.custom_op("ydt::mhc_predictor_prepare_bwd", mutates_args=())
def _prepare_backward(
    grad: torch.Tensor, raw: torch.Tensor, rstd: torch.Tensor, width: int
) -> tuple[torch.Tensor, torch.Tensor]:
    from .predictor_backward_cuda import prepare_predictor_backward_cuda

    projection, factor = torch.empty_like(grad), torch.empty_like(rstd)
    prepare_predictor_backward_cuda(
        grad, raw, rstd.flatten(), projection, factor.flatten(), width
    )
    return projection, factor


@_prepare_backward.register_fake
def _prepare_backward_fake(
    grad: torch.Tensor, raw: torch.Tensor, rstd: torch.Tensor, width: int
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(grad), torch.empty_like(rstd)


def _input_backward_torch(
    streams: torch.Tensor,
    weight: torch.Tensor,
    grad_projection: torch.Tensor,
    norm_factor: torch.Tensor,
) -> torch.Tensor:
    flat = streams.flatten(1).float()
    grad = grad_projection @ weight.float()
    return (grad + (2 * flat) * norm_factor).reshape_as(streams).to(streams.dtype)


@torch.library.custom_op("ydt::mhc_predictor_input_bwd", mutates_args=())
def _fused_input_backward(
    streams: torch.Tensor,
    weight: torch.Tensor,
    grad_projection: torch.Tensor,
    norm_factor: torch.Tensor,
    pre: torch.Tensor | None,
    collapsed_grad: torch.Tensor | None,
) -> torch.Tensor:
    from .predictor_backward_cuda import predictor_input_backward_cuda

    fuse_collapse = pre is not None
    output = torch.empty_like(streams)
    predictor_input_backward_cuda(
        streams,
        _aligned_weight(weight),
        grad_projection,
        norm_factor.flatten(),
        pre if pre is not None else grad_projection.new_empty((1, 1)),
        collapsed_grad if collapsed_grad is not None else streams.new_empty((1, 1)),
        output,
        fuse_collapse=fuse_collapse,
        token_block_size=16 if streams.shape[1] == 2 else 32,
        hidden_block_size=128 if streams.shape[1] == 2 else 256,
        num_threads=128,
    )
    return output


@_fused_input_backward.register_fake
def _fused_input_backward_fake(
    streams: torch.Tensor,
    weight: torch.Tensor,
    grad_projection: torch.Tensor,
    norm_factor: torch.Tensor,
    pre: torch.Tensor | None,
    collapsed_grad: torch.Tensor | None,
) -> torch.Tensor:
    return torch.empty_like(streams)


def _input_backward(
    streams: torch.Tensor,
    weight: torch.Tensor,
    grad_projection: torch.Tensor,
    norm_factor: torch.Tensor,
) -> torch.Tensor:
    return cast(
        "torch.Tensor",
        _fused_input_backward(
            streams, weight, grad_projection, norm_factor, None, None
        ),
    )


@torch.library.custom_op("ydt::mhc_collapse_coefficient_bwd", mutates_args=())
def _collapse_coefficient_backward(
    streams: torch.Tensor, grad: torch.Tensor
) -> torch.Tensor:
    from .predictor_backward_cuda import collapse_coefficient_backward_cuda

    output = streams.new_empty(streams.shape[:2], dtype=torch.float32)
    collapse_coefficient_backward_cuda(streams, grad, output)
    return output


@_collapse_coefficient_backward.register_fake
def _collapse_coefficient_backward_fake(
    streams: torch.Tensor, grad: torch.Tensor
) -> torch.Tensor:
    return streams.new_empty(streams.shape[:2], dtype=torch.float32)


class _Project(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, streams: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> torch.Tensor:
        streams, weight = streams.contiguous(), weight.contiguous()
        raw, rstd = cast(
            "tuple[torch.Tensor, torch.Tensor]", _project_fwd(streams, weight, eps)
        )
        ctx.save_for_backward(streams, weight, raw, rstd)
        return raw * rstd

    @staticmethod
    @autocast(device_type="cuda", enabled=False)
    def backward(
        ctx: Any, grad: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        streams, weight, raw, rstd = ctx.saved_tensors
        grad_projection, norm_factor = _prepare_backward(
            grad.float().contiguous(), raw, rstd, weight.shape[1]
        )
        dx = (
            _input_backward(streams, weight, grad_projection, norm_factor)
            if ctx.needs_input_grad[0]
            else None
        )
        dw = (
            (grad_projection.T @ streams.flatten(1).float()).to(weight.dtype)
            if ctx.needs_input_grad[1]
            else None
        )
        return dx, dw, None


def project(
    streams: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    fallback: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    if not is_supported(streams, weight):
        return fallback(streams)
    return cast("torch.Tensor", _Project.apply(streams, weight, eps))  # type: ignore[no-untyped-call]


class _Read(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        streams: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
        norm_eps: float,
        hc_eps: float,
        iterations: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from .mhc import _collapse_fwd, _split_fwd

        streams, weight = streams.contiguous(), weight.contiguous()
        ctx.scale_dtype, ctx.base_dtype = scale.dtype, base.dtype
        scale, base = scale.float().contiguous(), base.float().contiguous()
        raw, rstd = _project_fwd(streams, weight, norm_eps)
        mixes = raw * rstd
        pre, post, logits, combination = _split_fwd(
            mixes, scale, base, hc_eps, iterations
        )
        output = _collapse_fwd(streams, pre)
        ctx.save_for_backward(
            streams, weight, scale, base, raw, rstd, mixes, pre, post, logits
        )
        ctx.hc_eps, ctx.iterations = hc_eps, iterations
        return output, post, combination

    @staticmethod
    @autocast(device_type="cuda", enabled=False)
    def backward(
        ctx: Any,
        collapsed_grad: torch.Tensor,
        post_grad: torch.Tensor,
        combination_grad: torch.Tensor,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        None,
        None,
        None,
    ]:
        from .mhc import _split_bwd

        streams, weight, scale, base, raw, rstd, mixes, pre, post, logits = (
            ctx.saved_tensors
        )
        collapsed_grad = collapsed_grad.contiguous()
        pre_grad = _collapse_coefficient_backward(streams, collapsed_grad)
        grad, ds, db = _split_bwd(
            mixes,
            scale,
            base,
            post,
            logits,
            pre_grad,
            post_grad.contiguous(),
            combination_grad.contiguous(),
            ctx.hc_eps,
            ctx.iterations,
        )
        grad_projection, norm_factor = _prepare_backward(
            grad, raw, rstd, weight.shape[1]
        )
        # Preserve the BF16 boundaries of the two original gradient branches.
        dx = (
            _fused_input_backward(
                streams, weight, grad_projection, norm_factor, pre, collapsed_grad
            )
            if ctx.needs_input_grad[0]
            else None
        )
        dw = (
            (grad_projection.T @ streams.flatten(1).float()).to(weight.dtype)
            if ctx.needs_input_grad[1]
            else None
        )
        return dx, dw, ds.to(ctx.scale_dtype), db.to(ctx.base_dtype), None, None, None


@autocast(device_type="cuda", enabled=False)
def read(
    streams: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
    iterations: int,
    *,
    fallback: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not can_fuse_read(streams, weight):
        return fallback(streams)
    return cast(
        "tuple[torch.Tensor, torch.Tensor, torch.Tensor]",
        _Read.apply(streams, weight, scale, base, norm_eps, hc_eps, iterations),  # type: ignore[no-untyped-call]
    )
