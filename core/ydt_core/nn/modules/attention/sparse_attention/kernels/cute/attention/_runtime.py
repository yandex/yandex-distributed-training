# mypy: disable-error-code="import-untyped,import-not-found"

from __future__ import annotations

import importlib
import warnings
from collections import OrderedDict
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal

import cutlass as cl
import cutlass.cute as cute
import torch
from torch import Tensor

from .backends._gradients import finalize_gradient
from .routing import (
    MASK_GROUP_SIZE,
    can_pack_routes,
    prepare_merge,
    softmax_delta,
    sort_routes,
)

if TYPE_CHECKING:
    from collections.abc import Callable

Architecture = Literal["sm90", "sm100"]
_ALIGNMENT_BYTES = 16
_CACHE_LIMIT = 128
_LARGE_HEAD_DIM = 256
_PIPELINED_HEAD_DIM = 128
_MAX_16_WAY_CAPACITY = 2048
_SM100_MAX_SHARED_TOKENS = 65536
_cache_lock = Lock()
_cache: OrderedDict[tuple[object, ...], Any] = OrderedDict()


def check_architecture(query: Tensor, architecture: Architecture) -> None:
    capability = torch.cuda.get_device_capability(query.device)
    valid = capability[0] == (9 if architecture == "sm90" else 10)
    if not valid:
        raise RuntimeError(
            f"{architecture} does not support CUDA capability {capability}"
        )


def _ensure_aligned(tensor: Tensor) -> Tensor:
    # contiguous() alone would keep a shifted contiguous view.
    if tensor.data_ptr() % _ALIGNMENT_BYTES:
        return tensor.clone(memory_format=torch.contiguous_format)
    return tensor.contiguous()


def geometry(
    query: Tensor,
    key: Tensor,
    architecture: Architecture,
    *,
    backward: bool,
    capacity: int = 0,
) -> tuple[int, int]:
    heads = min(query.shape[1] // key.shape[1], 16)
    if _wide_mha(query, key):
        return (128 if backward else 64), heads
    if architecture == "sm100":
        rows = 64 if query.shape[2] == _LARGE_HEAD_DIM and not backward else 128
        group_limit = 16 if backward and query.shape[2] == _LARGE_HEAD_DIM else 8
        if query.shape[2] == _PIPELINED_HEAD_DIM:
            # Keep the 8-way merge if doubling it would exceed shared memory or int32.
            if (
                backward
                and capacity <= _MAX_16_WAY_CAPACITY
                and can_pack_routes(16, key.shape[0])
            ):
                group_limit = 16
        return min(group_limit, rows // heads), heads
    return (min(16, 128 // heads) if backward else min(8, 64 // heads)), heads


def _sm100_shared_table(
    query: Tensor, key: Tensor, ratio: int, capacity: int, scale: float
) -> bool:
    heads = query.shape[1] // key.shape[1]
    return (
        query.shape[2] == _LARGE_HEAD_DIM
        and heads in (8, 12)
        and (ratio, capacity) == (4, 512)
        and max(query.shape[0], key.shape[0]) <= _SM100_MAX_SHARED_TOKENS
        and scale > 0
    )


def _wide_mha(query: Tensor, key: Tensor) -> bool:
    return query.shape[1] == key.shape[1] and query.shape[2] in (
        _PIPELINED_HEAD_DIM,
        _LARGE_HEAD_DIM,
    )


def _selection(
    query: Tensor,
    key: Tensor,
    indices: Tensor,
    ratio: int,
    architecture: Architecture,
    scale: float,
    *,
    backward: bool,
) -> tuple[int, int, int, tuple[Tensor, Tensor, Tensor, Tensor]]:
    """Prepare starts, masks and counts for one pass, keeping each query's tail."""
    capacity = indices.shape[1] - 3
    if architecture == "sm100" and _sm100_shared_table(
        query, key, ratio, capacity, scale
    ):
        heads = query.shape[1] // key.shape[1]
        group = 128 // heads
        span = max(2048, 1 << (key.shape[0] - 1).bit_length())
    else:
        group, heads = geometry(
            query, key, architecture, backward=backward, capacity=capacity
        )
        span = 0

    # SM90 pads the tail to a full tile. Both backends advance in steps of 64.
    tail = group * (ratio - 1)
    if architecture == "sm90":
        tail = (tail + 63) // 64 * 64
    if tail + group * capacity * ratio > 2**31 - 64:
        raise ValueError("Merged route offsets must fit in int32")
    buffers = prepare_merge(
        indices, group, key.shape[0], span, sm90=architecture == "sm90"
    )
    return group, heads, span, (indices, *buffers)


def launch(
    architecture: Architecture,
    backward: bool,
    dim: int,
    ratio: int,
    group: int,
    heads: int,
    span: int,
    tensors: tuple[Tensor, ...],
    scale: float,
) -> None:
    capability = torch.cuda.get_device_capability(tensors[0].device)
    int64_index_cast = any(t.numel() > 2**31 for t in tensors)
    # Only compact [tokens, heads, D] buffers use vectorized accesses.
    # An unsorted route slice can start at any int32 offset without changing the kernel.
    alignments = tuple(_ALIGNMENT_BYTES if t.ndim == 3 else None for t in tensors)  # noqa: PLR2004
    key = (
        architecture,
        backward,
        tensors[0].device,
        capability,
        dim,
        ratio,
        group,
        heads,
        span,
        scale,
        int64_index_cast,
        alignments,
        tuple((tuple(t.shape[1:]), t.dtype) for t in tensors),
    )
    with _cache_lock:
        if key not in _cache:
            suffix = "_backward" if backward else "_forward"
            module = importlib.import_module(
                f"{__package__}.backends.{architecture}_cute.{suffix}"
            )
            if architecture == "sm90":
                props = torch.cuda.get_device_properties(tensors[0].device)
                options = {"merge_blocks": 2 * props.multi_processor_count}
            else:
                options = {"span": span}
            kernel_cls = module.Backward if backward else module.Forward
            kernel = kernel_cls(dim, ratio, group=group, heads=heads, **options)
            args = []
            for t, alignment in zip(tensors, alignments, strict=True):
                dtype = {
                    torch.bfloat16: cl.BFloat16,
                    torch.float32: cl.Float32,
                    torch.int32: cl.Int32,
                    torch.int64: cl.Int64,
                }[t.dtype]
                shape = (cute.sym_int(), *t.shape[1:])
                args.append(
                    cute.runtime.make_fake_compact_tensor(
                        dtype,
                        shape,
                        stride_order=tuple(reversed(range(t.ndim))),
                        assumed_align=alignment,
                    )
                )
            _cache[key] = cute.compile(
                kernel,
                *args,
                scale,
                int64_index_cast,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            if len(_cache) > _CACHE_LIMIT:
                _cache.popitem(last=False)
        _cache.move_to_end(key)
        compiled = _cache[key]
    compiled(*(t.detach() for t in tensors))


@torch.no_grad()
def forward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    indices: Tensor,
    ratio: int,
    architecture: Architecture,
    scale: float,
    *,
    save_for_backward: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    check_architecture(query, architecture)
    group, heads, span, selection = _selection(
        query, key, indices, ratio, architecture, scale, backward=False
    )
    output_dtype = torch.float32 if save_for_backward else query.dtype
    out = torch.empty(query.shape, device=query.device, dtype=output_dtype)
    public = (
        torch.empty_like(query)
        if architecture == "sm100" and save_for_backward
        else out
    )
    extra = (public,) if architecture == "sm100" else ()
    lse = torch.empty(query.shape[:2], device=query.device, dtype=torch.float32)
    launch(
        architecture,
        False,
        query.shape[2],
        ratio,
        group,
        heads,
        span,
        (query, key, value, *selection, out, lse, *extra),
        scale,
    )
    del selection
    # SM100 writes BF16 directly alongside the saved FP32 output.
    # In inference the custom op must not return two aliases of out.
    saved = out if save_for_backward else out.new_empty((0,), dtype=torch.float32)
    return public.to(query.dtype), saved, lse


@torch.no_grad()
def backward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    output: Tensor,
    lse: Tensor,
    routes: Tensor,
    grad: Tensor,
    ratio: int,
    architecture: Architecture,
    scale: float,
) -> tuple[Tensor, Tensor, Tensor]:
    group, heads, span, selection = _selection(
        query, key, routes, ratio, architecture, scale, backward=True
    )
    delta = softmax_delta(output, grad)
    extra = (output,) if architecture == "sm90" else ()
    dq = torch.empty(query.shape, device=query.device, dtype=query.dtype)
    dk = torch.zeros(key.shape, device=key.device, dtype=torch.float32)
    dv = torch.zeros(value.shape, device=value.device, dtype=torch.float32)
    launch(
        architecture,
        True,
        query.shape[2],
        ratio,
        group,
        heads,
        span,
        (
            query,
            key,
            value,
            grad,
            lse,
            delta,
            *extra,
            *selection,
            dq,
            dk,
            dv,
        ),
        scale,
    )
    # Release route storage before allocating the final BF16 gradients.
    del selection, delta
    # Release the FP32 dK workspace before allocating the dV output.
    dk = finalize_gradient(dk, key.dtype, head_major=architecture == "sm90")
    dv = finalize_gradient(dv, value.dtype, head_major=architecture == "sm90")
    return dq, dk, dv


def _save_routes(indices: Tensor) -> Tensor:
    # Dynamo cannot test is_inference() and Inductor may elide a plain clone.
    # An opaque copy gives AOTAutograd a normal tensor to save for backward.
    return indices.clone(memory_format=torch.contiguous_format)


def _fake_save_routes(indices: Tensor) -> Tensor:
    return indices.new_empty(indices.shape)


def _fake_forward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    routes: Tensor,
    ratio: int,
    scale: float,
    training: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    return (
        query.new_empty(query.shape),
        query.new_empty(query.shape if training else (0,), dtype=torch.float32),
        query.new_empty(query.shape[:2], dtype=torch.float32),
    )


def _fake_backward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    output: Tensor,
    lse: Tensor,
    routes: Tensor,
    grad: Tensor,
    ratio: int,
    scale: float,
) -> tuple[Tensor, Tensor, Tensor]:
    return (
        query.new_empty(query.shape),
        key.new_empty(key.shape),
        value.new_empty(value.shape),
    )


def _setup_context(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, ...]
) -> None:
    query, key, value, routes, ctx.ratio, ctx.scale, _ = inputs
    _, saved, lse = output
    ctx.mark_non_differentiable(saved, lse)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(query, key, value, saved, lse, routes)


def _register_attention_ops(
    architecture: Architecture,
) -> tuple[Callable[[Tensor], Tensor], Callable[..., tuple[Tensor, Tensor, Tensor]]]:
    save_routes = torch.library.custom_op(
        f"ydt::{architecture}_save_routes", _save_routes, mutates_args=()
    )
    save_routes.register_fake(_fake_save_routes)

    @torch.library.custom_op(
        f"ydt::{architecture}_sparse_attention_fwd", mutates_args=()
    )
    def forward_op(
        query: Tensor,
        key: Tensor,
        value: Tensor,
        routes: Tensor,
        ratio: int,
        scale: float,
        training: bool,
    ) -> tuple[Tensor, Tensor, Tensor]:
        query, key, value = (_ensure_aligned(t) for t in (query, key, value))
        return forward(
            query,
            key,
            value,
            routes,
            ratio,
            architecture,
            scale,
            save_for_backward=training,
        )

    @torch.library.custom_op(
        f"ydt::{architecture}_sparse_attention_bwd", mutates_args=()
    )
    def backward_op(
        query: Tensor,
        key: Tensor,
        value: Tensor,
        output: Tensor,
        lse: Tensor,
        routes: Tensor,
        grad: Tensor,
        ratio: int,
        scale: float,
    ) -> tuple[Tensor, Tensor, Tensor]:
        query, key, value, grad = (
            _ensure_aligned(t) for t in (query, key, value, grad)
        )
        return backward(
            query, key, value, output, lse, routes, grad, ratio, architecture, scale
        )

    def gradients(ctx: Any, grad: Tensor, _saved: None, _lse: None) -> tuple[Any, ...]:
        dq, dk, dv = backward_op(*ctx.saved_tensors, grad, ctx.ratio, ctx.scale)
        return dq, dk, dv, None, None, None, None

    forward_op.register_fake(_fake_forward)
    backward_op.register_fake(_fake_backward)
    forward_op.register_autograd(gradients, setup_context=_setup_context)
    return save_routes, forward_op


_OPS = {
    "sm90": _register_attention_ops("sm90"),
    "sm100": _register_attention_ops("sm100"),
}


def attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    indices: Tensor,
    ratio: int,
    architecture: Architecture,
    scale: float,
    *,
    presorted: bool = False,
) -> Tensor:
    query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
    needs_backward = torch.is_grad_enabled() and any(
        t.requires_grad for t in (query, key, value)
    )
    if needs_backward and torch.are_deterministic_algorithms_enabled():
        message = "Sparse attention atomic backward is nondeterministic"
        if not torch.is_deterministic_algorithms_warn_only_enabled():
            raise RuntimeError(message)
        warnings.warn(message, stacklevel=2)
    capacity = indices.shape[1] - 3
    if architecture == "sm100" and (
        indices.numel() >= 2**31 or (capacity + 1) * ratio * MASK_GROUP_SIZE >= 2**31
    ):
        raise ValueError("Route offsets must fit in int32")

    save_routes, forward_op = _OPS[architecture]
    # Only the SM100 bitonic merge needs sorted inputs. Sort once for both passes.
    if (
        architecture == "sm90"
        or presorted
        or _sm100_shared_table(query, key, ratio, capacity, scale)
        or _wide_mha(query, key)
    ):
        if needs_backward and (torch.compiler.is_compiling() or indices.is_inference()):
            routes = save_routes(indices)
        else:
            routes = indices.contiguous()
    else:
        routes = sort_routes(indices)
    public, _, _ = forward_op(query, key, value, routes, ratio, scale, needs_backward)
    return public
