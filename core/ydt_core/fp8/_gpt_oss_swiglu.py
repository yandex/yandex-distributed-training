# ruff: noqa: PLR2004, N803
# mypy: disable-error-code="no-untyped-def,misc,no-untyped-call"

from collections.abc import Sequence

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from ydt_core.fp8._expert_bias import expert_bias_grad
from ydt_core.fp8.swiglu._activation import (
    SwiGLU,
    _swiglu_bwd_kernel,
    _swiglu_fwd_kernel,
)
from ydt_core.fp8.swiglu._common import _MAX_E4M3_VAL, _MAX_FP32_VAL
from ydt_core.fp8.tensor import ACTIVATION_QUANT_SIZE, FP8BlockwiseTensor


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 1, "BLOCK_N": 1024}, num_warps=4),
        triton.Config({"BLOCK_M": 4, "BLOCK_N": 256}, num_warps=4),
        triton.Config({"BLOCK_M": 4, "BLOCK_N": 512}, num_warps=4),
        triton.Config({"BLOCK_M": 4, "BLOCK_N": 1024}, num_warps=8),
        triton.Config({"BLOCK_M": 8, "BLOCK_N": 256}, num_warps=4),
    ],
    key=["COLS"],
)
@triton.jit
def _down_bias_fwd_kernel(
    X,
    Probs,
    Bias,
    Experts,
    Out,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    expert = tl.load(Experts + rows, rows < ROWS, other=-1)
    valid = (rows < ROWS) & (expert >= 0)
    mask = valid[:, None] & (cols[None, :] < COLS)
    offsets = rows.to(tl.int64)[:, None] * COLS + cols[None, :]
    x = tl.load(X + offsets, mask, other=0).to(tl.float32)
    probs = tl.load(Probs + rows, valid, other=0).to(tl.float32)
    bias = tl.load(
        Bias + expert.to(tl.int64)[:, None] * COLS + cols[None, :], mask, other=0
    ).to(tl.float32)
    tl.store(
        Out + offsets,
        x + probs[:, None] * bias,
        (rows[:, None] < ROWS) & (cols[None, :] < COLS),
    )


@triton_op("ydt::fp8.gpt_oss_down_bias", mutates_args=())
def gpt_oss_down_bias(
    x: torch.Tensor,
    probs: torch.Tensor,
    bias: torch.Tensor,
    experts: torch.Tensor,
    aligned_batch_sizes: torch.Tensor,
) -> torch.Tensor:
    assert bias.shape == (aligned_batch_sizes.numel(), x.shape[1])
    assert experts.shape == probs.shape == (x.shape[0],)
    assert bias.dtype in (torch.bfloat16, torch.float32)
    for tensor in (x, probs, bias, experts, aligned_batch_sizes):
        assert tensor.is_contiguous()
        assert tensor.device == x.device
    output = torch.empty_like(x)
    wrap_triton(_down_bias_fwd_kernel)[
        lambda meta: (
            triton.cdiv(x.shape[0], meta["BLOCK_M"]),
            triton.cdiv(x.shape[1], meta["BLOCK_N"]),
        )
    ](x, probs, bias, experts, output, x.shape[0], x.shape[1])
    return output


@triton.jit
def _down_bias_grad_kernel(
    Grad,
    Bias,
    Experts,
    GradOut,
    ProbsGrad,
    COLS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    expert = tl.load(Experts + row)
    cols = tl.arange(0, BLOCK_N)
    offsets = row.to(tl.int64) * COLS + cols
    mask = (expert >= 0) & (cols < COLS)
    grad = tl.load(Grad + offsets, mask, other=0).to(tl.float32)
    bias = tl.load(Bias + expert.to(tl.int64) * COLS + cols, mask, other=0).to(
        tl.float32
    )
    # Padding must stay zero even when an inverse route points into an unused row.
    tl.store(GradOut + offsets, grad, cols < COLS)
    tl.store(ProbsGrad + row, tl.sum(grad * bias, axis=0))


@triton_op("ydt::fp8.gpt_oss_down_bias_grad", mutates_args=())
def _down_bias_grad(
    grad: torch.Tensor,
    bias: torch.Tensor,
    experts: torch.Tensor,
    probs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    grad_output = torch.empty_like(grad)
    grad_probs = torch.empty_like(probs)
    wrap_triton(_down_bias_grad_kernel)[(grad.shape[0],)](
        grad,
        bias,
        experts,
        grad_output,
        grad_probs,
        grad.shape[1],
        triton.next_power_of_2(grad.shape[1]),
    )
    return grad_output, grad_probs


def _down_bias_setup_context(ctx, inputs, output):
    _, probs, bias, experts, aligned_batch_sizes = inputs
    ctx.save_for_backward(probs, bias, experts, aligned_batch_sizes)


def _down_bias_backward(ctx, grad):
    probs, bias, experts, aligned_batch_sizes = ctx.saved_tensors
    grad_output, grad_probs = _down_bias_grad(grad.contiguous(), bias, experts, probs)
    grad_bias = (
        expert_bias_grad(
            grad_output,
            experts,
            aligned_batch_sizes.cumsum(0, dtype=torch.int32),
            bias,
            probs,
        )
        if ctx.needs_input_grad[2]
        else None
    )
    return (
        grad_output,
        grad_probs if ctx.needs_input_grad[1] else None,
        grad_bias,
        None,
        None,
    )


gpt_oss_down_bias.register_autograd(
    _down_bias_backward, setup_context=_down_bias_setup_context
)


@triton.jit
def gpt_oss_swiglu_forward(activated, linear):
    # Keep clamp membership before FP8 rounding, including derivatives at the bounds.
    clip_mask = (
        (activated <= 7.0).to(tl.uint8)
        | ((linear >= -7.0).to(tl.uint8) << 1)
        | ((linear <= 7.0).to(tl.uint8) << 2)
    )
    activated = tl.minimum(activated, 7.0)
    linear = tl.minimum(tl.maximum(linear, -7.0), 7.0)
    value = activated.to(tl.float32)
    silu = (value * tl.sigmoid(1.702 * value)).to(tl.bfloat16)
    shifted_linear = (linear.to(tl.float32) + 1.0).to(tl.bfloat16)
    return activated, linear, silu, shifted_linear, clip_mask


@triton.jit
def gpt_oss_swiglu_backward(activated, linear, clip_mask):
    activated_grad = (clip_mask & 1) != 0
    linear_above_min = (clip_mask & 2) != 0
    linear_below_max = (clip_mask & 4) != 0

    # Recover saturated values exactly; quantized values can drift across a bound.
    activated = tl.where(activated_grad, tl.minimum(activated, 7.0), 7.0)
    linear = tl.where(linear_above_min, tl.maximum(linear, -7.0), -7.0)
    linear = tl.where(linear_below_max, tl.minimum(linear, 7.0), 7.0)
    shifted_linear = linear + 1.0
    sigmoid = tl.sigmoid(1.702 * activated)
    silu = activated * sigmoid

    hidden = silu * shifted_linear
    d_activated = tl.where(
        activated_grad,
        shifted_linear * sigmoid * (1.0 + 1.702 * activated * (1.0 - sigmoid)),
        0.0,
    )
    d_linear = tl.where(linear_above_min & linear_below_max, silu, 0.0)
    return hidden, d_activated, d_linear


@triton.jit
def _gpt_oss_swiglu_fwd_kernel(
    m1_ptr,
    m2_ptr,
    probs_ptr,
    m1_out_quant_ptr,
    m1_scale_out_ptr,
    m2_out_quant_ptr,
    m2_scale_out_ptr,
    dst_ptr,
    scale_dst_ptr,
    clip_mask_ptr,
    up_bias_ptr,
    gate_bias_ptr,
    experts_ptr,
    ROWS,
    ROW_SIZE: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
    QUANT_BLOCK_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    _MAX_E4M3_VAL: tl.constexpr,
    _MAX_FP32_VAL: tl.constexpr,
    UP_BIAS: tl.constexpr,
    GATE_BIAS: tl.constexpr,
    MASK_EXPERTS: tl.constexpr,
):
    _swiglu_fwd_kernel(
        m1_ptr,
        m2_ptr,
        probs_ptr,
        m1_out_quant_ptr,
        m1_scale_out_ptr,
        m2_out_quant_ptr,
        m2_scale_out_ptr,
        dst_ptr,
        scale_dst_ptr,
        clip_mask_ptr,
        up_bias_ptr,
        gate_bias_ptr,
        experts_ptr,
        ROWS=ROWS,
        ROW_SIZE=ROW_SIZE,
        ROWS_PER_BLOCK=ROWS_PER_BLOCK,
        QUANT_BLOCK_SIZE=QUANT_BLOCK_SIZE,
        BLOCK_SIZE=BLOCK_SIZE,
        _MAX_E4M3_VAL=_MAX_E4M3_VAL,
        _MAX_FP32_VAL=_MAX_FP32_VAL,
        SAVE_STATE=True,
        ACTIVATION=gpt_oss_swiglu_forward,
        UP_BIAS=UP_BIAS,
        GATE_BIAS=GATE_BIAS,
        MASK_EXPERTS=MASK_EXPERTS,
    )


@triton.jit
def _gpt_oss_swiglu_bwd_kernel(
    m1_fp8_ptr,
    m1_scale_ptr,
    m2_fp8_ptr,
    m2_scale_ptr,
    m3_grad_ptr,
    probs_ptr,
    m1_grad_fp8_ptr,
    m1_grad_scale_ptr,
    m1_grad_bf16_ptr,
    m2_grad_fp8_ptr,
    m2_grad_scale_ptr,
    m2_grad_bf16_ptr,
    m3_bfp16_ptr,
    probs_grad_ptr,
    clip_mask_ptr,
    experts_ptr,
    ROWS,
    ROW_SIZE: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
    QUANT_BLOCK_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    _MAX_E4M3_VAL: tl.constexpr,
    _MAX_FP32_VAL: tl.constexpr,
    MASK_EXPERTS: tl.constexpr,
):
    _swiglu_bwd_kernel(
        m1_fp8_ptr,
        m1_scale_ptr,
        m2_fp8_ptr,
        m2_scale_ptr,
        m3_grad_ptr,
        probs_ptr,
        m1_grad_fp8_ptr,
        m1_grad_scale_ptr,
        m1_grad_bf16_ptr,
        m2_grad_fp8_ptr,
        m2_grad_scale_ptr,
        m2_grad_bf16_ptr,
        m3_bfp16_ptr,
        probs_grad_ptr,
        clip_mask_ptr,
        experts_ptr,
        ROWS=ROWS,
        ROW_SIZE=ROW_SIZE,
        ROWS_PER_BLOCK=ROWS_PER_BLOCK,
        QUANT_BLOCK_SIZE=QUANT_BLOCK_SIZE,
        BLOCK_SIZE=BLOCK_SIZE,
        _MAX_E4M3_VAL=_MAX_E4M3_VAL,
        _MAX_FP32_VAL=_MAX_FP32_VAL,
        SAVE_STATE=True,
        ACTIVATION=gpt_oss_swiglu_backward,
        MASK_EXPERTS=MASK_EXPERTS,
    )


@triton_op(
    "ydt::gpt_oss.fp8_swiglu_fwd",
    mutates_args=(
        "m1_fp8_out",
        "m1_scale_out",
        "m2_fp8_out",
        "m2_scale_out",
        "dst",
        "dst_scale_ptr",
        "clip_mask",
    ),
)
def swiglu_fwd(
    m1: torch.Tensor,
    m2: torch.Tensor,
    probs: torch.Tensor,
    m1_fp8_out: torch.Tensor,
    m1_scale_out: torch.Tensor,
    m2_fp8_out: torch.Tensor,
    m2_scale_out: torch.Tensor,
    dst: torch.Tensor,
    dst_scale_ptr: torch.Tensor,
    quant_block_size: int,
    block_size: int = 1024,
    rows_per_block: int = 4,
    clip_mask: torch.Tensor | None = None,
    up_bias: torch.Tensor | None = None,
    gate_bias: torch.Tensor | None = None,
    experts: torch.Tensor | None = None,
) -> None:
    assert m1.is_contiguous()
    assert m2.is_contiguous()
    assert dst.is_contiguous()

    assert block_size % rows_per_block == 0
    assert (block_size // rows_per_block) % quant_block_size == 0

    assert m1.size(-1) % quant_block_size == 0
    assert m2.size(-1) % quant_block_size == 0

    assert m1.size(-1) % (block_size // rows_per_block) == 0, (
        f"{m1.size()}, {block_size}"
    )

    assert probs.shape[0] == m1.shape[0]
    assert clip_mask is not None and clip_mask.shape == m1.shape
    assert clip_mask.dtype == torch.uint8 and clip_mask.is_contiguous()
    if experts is not None:
        assert experts.shape == probs.shape and experts.is_contiguous()
    for bias in (up_bias, gate_bias):
        if bias is not None:
            assert experts is not None and bias.is_contiguous()
            assert bias.ndim == 2 and bias.shape[1] == m1.shape[1]
            assert bias.dtype in (torch.bfloat16, torch.float32)

    def grid(meta):
        return (triton.cdiv(m1.shape[0], meta["ROWS_PER_BLOCK"]),)

    wrap_triton(_gpt_oss_swiglu_fwd_kernel)[grid](
        m1,
        m2,
        probs,
        m1_fp8_out,
        m1_scale_out,
        m2_fp8_out,
        m2_scale_out,
        dst,
        dst_scale_ptr,
        clip_mask,
        up_bias,
        gate_bias,
        experts,
        ROWS=m1.shape[0],
        ROW_SIZE=m1.shape[-1],
        ROWS_PER_BLOCK=rows_per_block,
        BLOCK_SIZE=block_size,
        QUANT_BLOCK_SIZE=quant_block_size,
        _MAX_E4M3_VAL=_MAX_E4M3_VAL,
        _MAX_FP32_VAL=_MAX_FP32_VAL,
        UP_BIAS=up_bias is not None,
        GATE_BIAS=gate_bias is not None,
        MASK_EXPERTS=experts is not None,
    )


@triton_op(
    "ydt::gpt_oss.fp8_swiglu_bwd",
    mutates_args=(
        "m1_grad_fp8",
        "m1_grad_scale",
        "m1_grad_bf16",
        "m2_grad_fp8",
        "m2_grad_scale",
        "m2_grad_bf16",
        "m3_bf16",
        "probs_grad",
    ),
)
def swiglu_bwd(
    m1_fp8: torch.Tensor,
    m1_scale: torch.Tensor,
    m2_fp8: torch.Tensor,
    m2_scale: torch.Tensor,
    m3_grad: torch.Tensor,
    probs: torch.Tensor,
    m1_grad_fp8: torch.Tensor,
    m1_grad_scale: torch.Tensor,
    m1_grad_bf16: torch.Tensor,
    m2_grad_fp8: torch.Tensor,
    m2_grad_scale: torch.Tensor,
    m2_grad_bf16: torch.Tensor,
    m3_bf16: torch.Tensor,
    probs_grad: torch.Tensor,
    quant_block_size: int,
    rows_per_block: int = 4,
    block_size: int = 1024,
    clip_mask: torch.Tensor | None = None,
    experts: torch.Tensor | None = None,
) -> None:
    assert m1_fp8.is_contiguous()
    assert m2_fp8.is_contiguous()
    assert m3_grad.is_contiguous()

    assert block_size % rows_per_block == 0
    assert (block_size // rows_per_block) % quant_block_size == 0

    assert m1_fp8.size(-1) % quant_block_size == 0
    assert m2_fp8.size(-1) % quant_block_size == 0

    assert m1_fp8.size(-1) % (block_size // quant_block_size) == 0

    assert probs.shape[0] == m1_fp8.shape[0]
    assert clip_mask is not None and clip_mask.shape == m1_fp8.shape
    assert clip_mask.dtype == torch.uint8 and clip_mask.is_contiguous()

    def grid(meta):
        return (triton.cdiv(m1_fp8.shape[0], meta["ROWS_PER_BLOCK"]),)

    wrap_triton(_gpt_oss_swiglu_bwd_kernel)[grid](
        m1_fp8,
        m1_scale,
        m2_fp8,
        m2_scale,
        m3_grad,
        probs,
        m1_grad_fp8,
        m1_grad_scale,
        m1_grad_bf16,
        m2_grad_fp8,
        m2_grad_scale,
        m2_grad_bf16,
        m3_bf16,
        probs_grad,
        clip_mask,
        experts,
        ROWS=m1_fp8.shape[0],
        ROW_SIZE=m1_fp8.shape[-1],
        ROWS_PER_BLOCK=rows_per_block,
        BLOCK_SIZE=block_size,
        QUANT_BLOCK_SIZE=quant_block_size,
        _MAX_E4M3_VAL=_MAX_E4M3_VAL,
        _MAX_FP32_VAL=_MAX_FP32_VAL,
        MASK_EXPERTS=experts is not None,
    )


class GPTOSSSwiGLU(SwiGLU):
    @staticmethod
    def forward(
        inter_bf16: torch.Tensor,
        gate_bf16: torch.Tensor,
        probs: torch.Tensor,
        inter: FP8BlockwiseTensor,
        gate: FP8BlockwiseTensor,
        out: FP8BlockwiseTensor,
        moe_indices: torch.Tensor,
        block_size: int,
        num_experts: int,
        *parameters: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        up_bias, gate_bias = parameters
        for bias in (up_bias, gate_bias):
            if bias is not None:
                assert bias.shape == (num_experts, inter_bf16.shape[1])
                assert bias.is_contiguous()
                assert bias.dtype in (torch.bfloat16, torch.float32)
                assert bias.device == inter_bf16.device
        clip_mask = torch.empty_like(inter_bf16, dtype=torch.uint8)
        swiglu_fwd(
            inter_bf16,
            gate_bf16,
            probs,
            inter._data,
            inter._scale,
            gate._data,
            gate._scale,
            out._data,
            out._scale,
            quant_block_size=ACTIVATION_QUANT_SIZE[1],
            block_size=block_size,
            clip_mask=clip_mask,
            up_bias=up_bias,
            gate_bias=gate_bias,
            experts=moe_indices,
        )
        return clip_mask, up_bias, gate_bias

    @staticmethod
    def backward(
        inter: FP8BlockwiseTensor,
        gate: FP8BlockwiseTensor,
        grad_bf16: torch.Tensor,
        probs: torch.Tensor,
        inter_grad_fp8: torch.Tensor,
        inter_grad_scale: torch.Tensor,
        inter_grad_bf16: torch.Tensor,
        gate_grad_fp8: torch.Tensor,
        gate_grad_scale: torch.Tensor,
        gate_grad_bf16: torch.Tensor,
        out_bf16: torch.Tensor,
        probs_grad: torch.Tensor,
        moe_indices: torch.Tensor,
        grad_offs: torch.Tensor,
        block_size: int,
        saved_tensors: Sequence[torch.Tensor | None],
    ) -> tuple[torch.Tensor | None, ...]:
        clip_mask, up_bias, gate_bias = saved_tensors
        swiglu_bwd(
            inter._data,
            inter._scale,
            gate._data,
            gate._scale,
            grad_bf16,
            probs,
            inter_grad_fp8,
            inter_grad_scale,
            inter_grad_bf16,
            gate_grad_fp8,
            gate_grad_scale,
            gate_grad_bf16,
            out_bf16,
            probs_grad,
            quant_block_size=ACTIVATION_QUANT_SIZE[1],
            block_size=block_size,
            clip_mask=clip_mask,
            experts=moe_indices,
        )
        up_bias_grad = (
            expert_bias_grad(inter_grad_bf16, moe_indices, grad_offs, up_bias)
            if up_bias is not None
            else None
        )
        gate_bias_grad = (
            expert_bias_grad(gate_grad_bf16, moe_indices, grad_offs, gate_bias)
            if gate_bias is not None
            else None
        )
        return up_bias_grad, gate_bias_grad
