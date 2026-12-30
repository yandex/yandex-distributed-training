# ruff: noqa: N803, N806, PLR2004
# mypy: disable-error-code="no-untyped-def,misc"

from typing import cast

import torch
import triton
import triton.language as tl


@triton.jit(
    do_not_specialize=["num_seqs", "S", "stride_hist_c"],
)
def _depthwise_causal_conv1d_fwd_kernel(
    x_ptr,  # [S, C]
    seq_offsets_ptr,  # [num_seqs + 1]
    weight_ptr,  # [C, 1, K]
    old_hist_ptr,  # [C, num_seqs, SAVE_LAST]
    y_ptr,  # [S, C]
    num_seqs,
    S,
    C: tl.constexpr,
    stride_x_s: tl.constexpr,
    stride_x_c: tl.constexpr,
    stride_w_c: tl.constexpr,
    stride_w_k: tl.constexpr,
    stride_hist_c,
    stride_hist_seq: tl.constexpr,
    stride_hist_t: tl.constexpr,
    stride_y_s: tl.constexpr,
    stride_y_c: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    DILATION: tl.constexpr,
    SAVE_LAST: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Widen before stride multiplication: S * C may exceed signed int32.
    pid_m = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)

    global_pos = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    mask_m = global_pos < S
    mask_c = offs_c < C

    # Find seq_id for each global token position.
    # sequence_offsets[seq_id] <= global_pos < sequence_offsets[seq_id + 1]
    lo = tl.zeros((BLOCK_M,), dtype=tl.int64)
    hi = tl.full((BLOCK_M,), num_seqs, dtype=tl.int64)

    for _ in tl.range(0, SEARCH_STEPS):
        mid = (lo + hi) // 2
        mid_next = tl.load(
            seq_offsets_ptr + mid + 1,
            mask=mid < num_seqs,
            other=S,
        )
        go_right = global_pos >= mid_next
        lo = tl.where(go_right, mid + 1, lo)
        hi = tl.where(go_right, hi, mid)

    seq_id = lo
    seq_start = tl.load(
        seq_offsets_ptr + seq_id,
        mask=mask_m & (seq_id < num_seqs),
        other=0,
    )

    acc = tl.zeros((BLOCK_M, BLOCK_C), dtype=tl.float32)

    for k in tl.static_range(0, KERNEL_SIZE):
        lag = (KERNEL_SIZE - 1 - k) * DILATION
        src_pos = global_pos - lag
        from_input = src_pos >= seq_start

        x_ptrs = x_ptr + src_pos[:, None] * stride_x_s + offs_c[None, :] * stride_x_c
        x_val = tl.load(
            x_ptrs,
            mask=from_input[:, None] & mask_m[:, None] & mask_c[None, :],
            other=0.0,
        )

        hist_idx = src_pos - seq_start + SAVE_LAST
        hist_ptrs = (
            old_hist_ptr
            + offs_c[None, :] * stride_hist_c
            + seq_id[:, None] * stride_hist_seq
            + hist_idx[:, None] * stride_hist_t
        )
        hist_val = tl.load(
            hist_ptrs,
            mask=(
                (~from_input)[:, None]
                & mask_m[:, None]
                & mask_c[None, :]
                & (hist_idx[:, None] >= 0)
                & (hist_idx[:, None] < SAVE_LAST)
                & (SAVE_LAST > 0)
            ),
            other=0.0,
        )

        src_val = tl.where(from_input[:, None], x_val, hist_val)
        w = tl.load(
            weight_ptr + offs_c * stride_w_c + k * stride_w_k,
            mask=mask_c,
            other=0.0,
        )

        acc += src_val.to(tl.float32) * w[None, :].to(tl.float32)

    y_ptrs = y_ptr + global_pos[:, None] * stride_y_s + offs_c[None, :] * stride_y_c
    tl.store(y_ptrs, acc, mask=mask_m[:, None] & mask_c[None, :])


@triton.jit(
    do_not_specialize=["stride_hist_c"],
)
def _depthwise_causal_conv1d_history_fwd_kernel(
    x_ptr,  # [S, C]
    seq_offsets_ptr,  # [num_seqs + 1]
    old_hist_ptr,  # [C, num_seqs, SAVE_LAST]
    new_hist_ptr,  # [C, num_seqs, SAVE_LAST]
    C: tl.constexpr,
    stride_x_s: tl.constexpr,
    stride_x_c: tl.constexpr,
    stride_hist_c,
    stride_hist_seq: tl.constexpr,
    stride_hist_t: tl.constexpr,
    SAVE_LAST: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_HIST: tl.constexpr,
):
    pid_seq = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)

    offs_hist = tl.arange(0, BLOCK_HIST)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    mask_hist = offs_hist < SAVE_LAST
    mask_c = offs_c < C

    seq_start = tl.load(seq_offsets_ptr + pid_seq).to(tl.int64)
    seq_end = tl.load(seq_offsets_ptr + pid_seq + 1).to(tl.int64)
    seq_len = seq_end - seq_start

    combined_pos = seq_len + offs_hist
    from_old = combined_pos < SAVE_LAST

    old_hist_ptrs = (
        old_hist_ptr
        + offs_c[None, :] * stride_hist_c
        + pid_seq * stride_hist_seq
        + combined_pos[:, None] * stride_hist_t
    )
    old_val = tl.load(
        old_hist_ptrs,
        mask=from_old[:, None] & mask_hist[:, None] & mask_c[None, :],
        other=0.0,
    )

    input_rel = combined_pos - SAVE_LAST
    safe_input_rel = tl.where(input_rel >= 0, input_rel, 0)

    x_new_ptrs = (
        x_ptr
        + (seq_start + safe_input_rel[:, None]) * stride_x_s
        + offs_c[None, :] * stride_x_c
    )
    new_val = tl.load(
        x_new_ptrs,
        mask=(
            (~from_old)[:, None]
            & mask_hist[:, None]
            & (input_rel[:, None] >= 0)
            & (input_rel[:, None] < seq_len)
            & mask_c[None, :]
        ),
        other=0.0,
    )

    new_hist_val = tl.where(from_old[:, None], old_val, new_val)

    new_hist_ptrs = (
        new_hist_ptr
        + offs_c[None, :] * stride_hist_c
        + pid_seq * stride_hist_seq
        + offs_hist[:, None] * stride_hist_t
    )
    tl.store(
        new_hist_ptrs,
        new_hist_val,
        mask=mask_hist[:, None] & mask_c[None, :],
    )


@triton.jit(
    do_not_specialize=["num_seqs", "S", "stride_hist_c"],
)
def _depthwise_causal_conv1d_bwd_kernel(
    dy_ptr,  # [S, C]
    x_ptr,  # [S, C]
    weight_ptr,  # [C, 1, K]
    seq_offsets_ptr,  # [num_seqs + 1]
    history_ptr,  # [C, num_seqs, SAVE_LAST]
    dx_ptr,  # [S, C]
    dweight_ptr,  # [C, 1, K]
    dcontext_ptr,
    COMPUTE_CONTEXT_GRAD: tl.constexpr,
    num_seqs,
    S,
    C: tl.constexpr,
    stride_dy_s: tl.constexpr,
    stride_dy_c: tl.constexpr,
    stride_x_s: tl.constexpr,
    stride_x_c: tl.constexpr,
    stride_w_c: tl.constexpr,
    stride_w_k: tl.constexpr,
    stride_hist_c,
    stride_hist_seq: tl.constexpr,
    stride_hist_t: tl.constexpr,
    stride_dx_s: tl.constexpr,
    stride_dx_c: tl.constexpr,
    stride_dw_c: tl.constexpr,
    stride_dw_k: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    DILATION: tl.constexpr,
    SAVE_LAST: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)

    global_pos = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    mask_m = global_pos < S
    mask_c = offs_c < C

    lo = tl.zeros((BLOCK_M,), dtype=tl.int64)
    hi = tl.full((BLOCK_M,), num_seqs, dtype=tl.int64)

    for _ in tl.range(0, SEARCH_STEPS):
        mid = (lo + hi) // 2
        mid_next = tl.load(
            seq_offsets_ptr + mid + 1,
            mask=mid < num_seqs,
            other=S,
        )
        go_right = global_pos >= mid_next
        lo = tl.where(go_right, mid + 1, lo)
        hi = tl.where(go_right, hi, mid)

    seq_id = lo
    seq_start = tl.load(
        seq_offsets_ptr + seq_id,
        mask=mask_m & (seq_id < num_seqs),
        other=0,
    )

    dy = tl.load(
        dy_ptr + global_pos[:, None] * stride_dy_s + offs_c[None, :] * stride_dy_c,
        mask=mask_m[:, None] & mask_c[None, :],
        other=0.0,
    )

    for k in tl.static_range(0, KERNEL_SIZE):
        lag = (KERNEL_SIZE - 1 - k) * DILATION
        src_pos = global_pos - lag
        from_input = src_pos >= seq_start

        x_ptrs = x_ptr + src_pos[:, None] * stride_x_s + offs_c[None, :] * stride_x_c
        x_val = tl.load(
            x_ptrs,
            mask=from_input[:, None] & mask_m[:, None] & mask_c[None, :],
            other=0.0,
        )

        hist_idx = src_pos - seq_start + SAVE_LAST
        hist_ptrs = (
            history_ptr
            + offs_c[None, :] * stride_hist_c
            + seq_id[:, None] * stride_hist_seq
            + hist_idx[:, None] * stride_hist_t
        )
        hist_val = tl.load(
            hist_ptrs,
            mask=(
                (~from_input)[:, None]
                & mask_m[:, None]
                & mask_c[None, :]
                & (hist_idx[:, None] >= 0)
                & (hist_idx[:, None] < SAVE_LAST)
                & (SAVE_LAST > 0)
            ),
            other=0.0,
        )

        src_val = tl.where(from_input[:, None], x_val, hist_val)
        w = tl.load(
            weight_ptr + offs_c * stride_w_c + k * stride_w_k,
            mask=mask_c,
            other=0.0,
        )

        d_src = dy.to(tl.float32) * w[None, :].to(tl.float32)

        tl.atomic_add(
            dx_ptr + src_pos[:, None] * stride_dx_s + offs_c[None, :] * stride_dx_c,
            d_src,
            mask=from_input[:, None] & mask_m[:, None] & mask_c[None, :],
        )

        if COMPUTE_CONTEXT_GRAD:
            tl.atomic_add(
                dcontext_ptr
                + offs_c[None, :] * stride_hist_c
                + seq_id[:, None] * stride_hist_seq
                + hist_idx[:, None] * stride_hist_t,
                d_src,
                mask=(
                    (~from_input)[:, None]
                    & mask_m[:, None]
                    & mask_c[None, :]
                    & (hist_idx[:, None] >= 0)
                    & (hist_idx[:, None] < SAVE_LAST)
                ),
            )

        dw_local = tl.sum(dy.to(tl.float32) * src_val.to(tl.float32), axis=0)
        tl.atomic_add(
            dweight_ptr + offs_c * stride_dw_c + k * stride_dw_k,
            dw_local,
            mask=mask_c,
        )


def _depthwise_causal_conv1d_fwd_triton(
    x: torch.Tensor,
    sequence_offsets: torch.Tensor,
    weight: torch.Tensor,
    history: torch.Tensor | None,
    kernel_size: int,
    dilation: int,
    is_prefill: bool,
    BLOCK_M: int = 64,
    BLOCK_C: int = 16,
    *,
    update_history: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    S, C = x.shape
    num_seqs = sequence_offsets.shape[0] - 1
    save_last = (kernel_size - 1) * dilation

    x = x.contiguous()
    sequence_offsets = sequence_offsets.contiguous()
    weight = weight.contiguous()

    if history is None or is_prefill:
        history = torch.zeros(C, num_seqs, save_last, device=x.device, dtype=x.dtype)
    else:
        assert history.shape == (C, num_seqs, save_last)
        history = history.contiguous()

    y = torch.empty_like(x)

    if S > 0:
        grid = (triton.cdiv(S, BLOCK_M), triton.cdiv(C, BLOCK_C))
        _depthwise_causal_conv1d_fwd_kernel[grid](
            x,
            sequence_offsets,
            weight,
            history,
            y,
            num_seqs,
            S=S,
            C=int(C),
            stride_x_s=int(x.stride(0)),
            stride_x_c=int(x.stride(1)),
            stride_w_c=int(weight.stride(0)),
            stride_w_k=int(weight.stride(2)),
            stride_y_s=int(y.stride(0)),
            stride_y_c=int(y.stride(1)),
            stride_hist_c=int(history.stride(0)) if save_last > 0 else 0,
            stride_hist_seq=int(history.stride(1)) if save_last > 0 else 0,
            stride_hist_t=int(history.stride(2)) if save_last > 0 else 1,
            KERNEL_SIZE=kernel_size,
            DILATION=dilation,
            SAVE_LAST=save_last,
            SEARCH_STEPS=32,
            BLOCK_M=BLOCK_M,
            BLOCK_C=BLOCK_C,
        )

    if not update_history or save_last == 0:
        return y, history, history

    new_history = torch.empty_like(history)
    block_hist = triton.next_power_of_2(save_last)
    grid_hist = (num_seqs, triton.cdiv(C, BLOCK_C))
    _depthwise_causal_conv1d_history_fwd_kernel[grid_hist](
        x,
        sequence_offsets,
        history,
        new_history,
        C=int(C),
        stride_x_s=int(x.stride(0)),
        stride_x_c=int(x.stride(1)),
        stride_hist_c=int(history.stride(0)),
        stride_hist_seq=int(history.stride(1)),
        stride_hist_t=int(history.stride(2)),
        SAVE_LAST=save_last,
        BLOCK_C=BLOCK_C,
        BLOCK_HIST=block_hist,
    )

    return y, new_history, history


def _depthwise_causal_conv1d_bwd_triton(
    dy: torch.Tensor,
    x: torch.Tensor,
    sequence_offsets: torch.Tensor,
    weight: torch.Tensor,
    history: torch.Tensor,
    kernel_size: int,
    dilation: int,
    BLOCK_M: int = 64,
    BLOCK_C: int = 16,
    *,
    compute_context_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    S, C = x.shape
    save_last = (kernel_size - 1) * dilation
    num_seqs = sequence_offsets.shape[0] - 1

    x = x.contiguous()
    sequence_offsets = sequence_offsets.contiguous()
    weight = weight.contiguous()
    history = history.contiguous()

    # Accumulate before rounding: long BF16 reductions can stop changing when
    # each tile's contribution becomes smaller than the accumulator's ULP.
    dx = torch.zeros_like(x, dtype=torch.float32)
    dweight = torch.zeros_like(weight, dtype=torch.float32)
    dcontext = (
        torch.zeros_like(history, dtype=torch.float32) if compute_context_grad else None
    )

    if S > 0:
        dy = dy.contiguous()
        grid = (triton.cdiv(S, BLOCK_M), triton.cdiv(C, BLOCK_C))
        _depthwise_causal_conv1d_bwd_kernel[grid](
            dy,
            x,
            weight,
            sequence_offsets,
            history,
            dx,
            dweight,
            dcontext if dcontext is not None else history,
            compute_context_grad,
            num_seqs,
            S=S,
            C=int(C),
            stride_dy_s=int(dy.stride(0)),
            stride_dy_c=int(dy.stride(1)),
            stride_x_s=int(x.stride(0)),
            stride_x_c=int(x.stride(1)),
            stride_w_c=int(weight.stride(0)),
            stride_w_k=int(weight.stride(2)),
            stride_dx_s=int(dx.stride(0)),
            stride_dx_c=int(dx.stride(1)),
            stride_dw_c=int(dweight.stride(0)),
            stride_dw_k=int(dweight.stride(2)),
            stride_hist_c=int(history.stride(0)) if save_last > 0 else 0,
            stride_hist_seq=int(history.stride(1)) if save_last > 0 else 0,
            stride_hist_t=int(history.stride(2)) if save_last > 0 else 1,
            KERNEL_SIZE=kernel_size,
            DILATION=dilation,
            SAVE_LAST=save_last,
            SEARCH_STEPS=32,
            BLOCK_M=BLOCK_M,
            BLOCK_C=BLOCK_C,
        )

    return (
        dx.to(x.dtype),
        dweight.to(weight.dtype),
        dcontext.to(history.dtype) if dcontext is not None else None,
    )


class DepthwiseCausalConv1dFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        sequence_offsets: torch.Tensor,
        weight: torch.Tensor,
        history: torch.Tensor | None,
        kernel_size: int,
        dilation: int,
        is_prefill: bool,
        update_history: bool,
    ):
        y, new_history, history_used = _depthwise_causal_conv1d_fwd_triton(
            x,
            sequence_offsets,
            weight,
            history,
            kernel_size,
            dilation,
            is_prefill,
            update_history=update_history,
        )
        ctx.kernel_size = kernel_size
        ctx.dilation = dilation

        ctx.save_for_backward(x, weight, history_used, sequence_offsets)
        ctx.set_materialize_grads(False)
        new_history = new_history.detach()
        ctx.mark_non_differentiable(new_history)

        return y, new_history

    @staticmethod
    def backward(ctx, dy: torch.Tensor | None, _dnew_history: torch.Tensor | None):
        if dy is None:
            return None, None, None, None, None, None, None, None

        x, weight, history, sequence_offsets = ctx.saved_tensors

        dx, dweight, dcontext = _depthwise_causal_conv1d_bwd_triton(
            dy,
            x,
            sequence_offsets,
            weight,
            history,
            ctx.kernel_size,
            ctx.dilation,
            compute_context_grad=ctx.needs_input_grad[3],
        )

        return (
            dx if ctx.needs_input_grad[0] else None,
            None,
            dweight if ctx.needs_input_grad[2] else None,
            dcontext,
            None,
            None,
            None,
            None,
        )


@torch.compiler.disable
def depthwise_causal_conv1d_triton(
    x: torch.Tensor,
    sequence_offsets: torch.Tensor,
    weight: torch.Tensor,
    history: torch.Tensor | None,
    kernel_size: int,
    dilation: int,
    is_prefill: bool = False,
    *,
    update_history: bool = False,
    context: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read history for convolution; only produce updated history when requested.

    Residual branches are flattened into channels: x/y are [S, C] with
    C = num_branches * hidden_size, weight is [C, 1, K], and history is
    [C, num_sequences, (K - 1) * dilation]. Each branch has its own weights
    and history; no reduction or convolution mixes different channels.
    Flatten contiguous branch/feature axes before calling; no branch-wise
    copies or extra kernel launches are needed, including for one branch.

    Without explicit context, prefill uses fresh zero history regardless of
    update_history. Explicit CP context is differentiable and never updated.
    Inference history and the returned cache remain detached from autograd.
    """
    assert x.dtype in (torch.float32, torch.bfloat16, torch.float16)
    assert x.ndim == 2 and weight.ndim == 3
    assert weight.shape == (x.shape[1], 1, kernel_size), (
        "Weight must be [num_branches * hidden_size, 1, kernel_size]."
    )

    return cast(
        "tuple[torch.Tensor, torch.Tensor]",
        DepthwiseCausalConv1dFunction.apply(  # type: ignore[no-untyped-call]
            x,
            sequence_offsets,
            weight,
            context
            if context is not None
            else (history.detach() if history is not None else None),
            kernel_size,
            dilation,
            is_prefill and context is None,
            update_history and context is None,
        ),
    )
