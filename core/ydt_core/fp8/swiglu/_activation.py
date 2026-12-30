# ruff: noqa: N806, N803
# mypy: disable-error-code="no-untyped-def,misc,no-untyped-call"

from collections.abc import Sequence

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from ydt_core.fp8.quantization.blockwise import compute_scale_from_amax
from ydt_core.fp8.tensor import ACTIVATION_QUANT_SIZE, FP8BlockwiseTensor

from ._common import _MAX_E4M3_VAL, _MAX_FP32_VAL


@triton.jit
def _silu_forward(activated, linear):
    value = activated.cast(tl.float32)
    silu = (value * tl.sigmoid(value)).cast(tl.bfloat16)
    return activated, linear, silu, linear, 0


@triton.jit
def _silu_backward(activated, linear, activation_state):
    sigmoid = tl.sigmoid(activated)
    sigmoid_linear = sigmoid * linear
    hidden = activated * sigmoid_linear
    d_activated = (1 + (1 - sigmoid) * activated) * sigmoid_linear
    d_linear = activated * sigmoid
    return hidden, d_activated, d_linear


@triton.jit
def _dequant_block_from_mxe4m3_kernel(
    src,
    scale,
    QUANT_BLOCK_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    DTYPE: tl.constexpr,
):
    """Dequantizes a block of e4m3 (8-bit float format) data back to a higher precision format.

    Args:
        src: Input quantized block in e4m3 format (BLOCK_SIZE elements).
        scale: Scaling factors for each quantization block (BLOCK_SIZE/QUANT_BLOCK_SIZE elements).
        QUANT_BLOCK_SIZE (tl.constexpr): Number of element in quantization block.
        BLOCK_SIZE (tl.constexpr): The size of the block to be processed by each program instance.
        DTYPE (tl.constexpr): Target data type for dequantized output (e.g., tl.float32).

    Returns:
        Dequantized output block in the specified DTYPE (BLOCK_SIZE elements).
    """
    tl.static_assert(BLOCK_SIZE % QUANT_BLOCK_SIZE == 0)
    QUANT_BLOCKS_PER_BLOCK: tl.constexpr = BLOCK_SIZE // QUANT_BLOCK_SIZE

    # [BLOCK_SIZE]
    src = src.to(tl.float32)
    # [QUANT_BLOCKS_PER_BLOCK, QUANT_BLOCK_SIZE]
    src = tl.reshape(src, (QUANT_BLOCKS_PER_BLOCK, QUANT_BLOCK_SIZE))

    # [QUANT_BLOCKS_PER_BLOCK, 1]
    scale = tl.expand_dims(scale, 1)

    # [QUANT_BLOCKS_PER_BLOCK, QUANT_BLOCK_SIZE]
    dst = src * scale

    # [BLOCK_SIZE]
    dst = tl.reshape(dst, (BLOCK_SIZE,))

    return dst.to(DTYPE)


@triton.jit
def _quant_block_to_mxe4m3_kernel(
    src,
    mask,
    QUANT_BLOCK_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    _MAX_E4M3_VAL: tl.constexpr,
    _MAX_FP32_VAL: tl.constexpr,
):
    """Quantizes a block of data to e4m3 (8-bit float format) format.

    Args:
        src: Input tensor.
        mask: Boolean mask indicating which elements in the block are valid.
        QUANT_BLOCK_SIZE (tl.constexpr): Number of element in quantization block.
        BLOCK_SIZE (tl.constexpr): The size of the block to be processed by each program instance.

    Returns:
        tuple: A tuple containing:
            - dst: Quantized output block in e4m3fn format (BLOCK_SIZE elements).
            - scale_inv: Inverse scaling factors for each quantization block (BLOCK_SIZE/QUANT_BLOCK_SIZE elements).
    """
    tl.static_assert(BLOCK_SIZE % QUANT_BLOCK_SIZE == 0)
    QUANT_BLOCKS_PER_BLOCK: tl.constexpr = BLOCK_SIZE // QUANT_BLOCK_SIZE

    src = src.to(tl.float32)
    src = tl.where(mask, src, 0.0)

    # [QUANT_BLOCKS_PER_BLOCK, QUANT_BLOCK_SIZE]
    src = tl.reshape(src, (QUANT_BLOCKS_PER_BLOCK, QUANT_BLOCK_SIZE))

    # [QUANT_BLOCKS_PER_BLOCK]
    amax = tl.max(tl.abs(src), axis=1)
    scale = compute_scale_from_amax(amax, _MAX_E4M3_VAL, _MAX_FP32_VAL)
    scale_inv = 1.0 / scale

    # [QUANT_BLOCKS_PER_BLOCK, QUANT_BLOCK_SIZE]
    dst = src * tl.expand_dims(scale, 1)

    # [BLOCK_SIZE]
    dst = tl.reshape(dst, (BLOCK_SIZE,))
    dst = dst.to(tl.float8e4nv)

    return dst, scale_inv


@triton.jit
def _swiglu_fwd_kernel(  # noqa: PLR0915
    m1_ptr,
    m2_ptr,
    probs_ptr,
    m1_out_quant_ptr,
    m1_scale_out_ptr,
    m2_out_quant_ptr,
    m2_scale_out_ptr,
    dst_ptr,
    scale_dst_ptr,
    activation_state_ptr,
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
    SAVE_STATE: tl.constexpr,
    ACTIVATION: tl.constexpr,
    UP_BIAS: tl.constexpr,
    GATE_BIAS: tl.constexpr,
    MASK_EXPERTS: tl.constexpr,
) -> None:
    IN_ROW_BLOCK_SIZE: tl.constexpr = BLOCK_SIZE // ROWS_PER_BLOCK
    size = tl.cast(ROWS, tl.int64) * tl.cast(ROW_SIZE, tl.int64)
    QUANT_BLOCKS_PER_ROW: tl.constexpr = ROW_SIZE // QUANT_BLOCK_SIZE
    QUANT_BLOCKS_PER_BLOCK: tl.constexpr = BLOCK_SIZE // QUANT_BLOCK_SIZE
    QUANT_BLOCKS_PER_ROW_BLOCK: tl.constexpr = IN_ROW_BLOCK_SIZE // QUANT_BLOCK_SIZE

    tl.static_assert(IN_ROW_BLOCK_SIZE % QUANT_BLOCK_SIZE == 0)
    scale_size = size // QUANT_BLOCK_SIZE

    pid = tl.program_id(axis=0)
    # Advance data and scale pointers by the large per-CTA base offset to avoid
    # int32 overflow; loop-local offsets are small and remain int32.
    row_start_scalar = pid.to(tl.int64) * ROWS_PER_BLOCK * ROW_SIZE
    m1_ptr += row_start_scalar
    m2_ptr += row_start_scalar
    m1_out_quant_ptr += row_start_scalar
    m2_out_quant_ptr += row_start_scalar
    dst_ptr += row_start_scalar
    if SAVE_STATE:
        activation_state_ptr += row_start_scalar
    scale_base = pid.to(tl.int64) * ROWS_PER_BLOCK * QUANT_BLOCKS_PER_ROW
    m1_scale_out_ptr += scale_base
    m2_scale_out_ptr += scale_base
    scale_dst_ptr += scale_base
    # Remaining elements / scale-elements in this CTA (fits in int32)
    local_size = size - row_start_scalar
    local_scale_size = scale_size - scale_base

    p_offs = pid * ROWS_PER_BLOCK + tl.arange(0, ROWS_PER_BLOCK)
    p_mask = p_offs < ROWS
    if MASK_EXPERTS:
        experts = tl.load(experts_ptr + p_offs, p_mask, other=-1)
        p_mask &= experts >= 0
    p = tl.load(probs_ptr + p_offs, mask=p_mask, other=0).reshape(ROWS_PER_BLOCK, 1)
    for row_block_offset in range(0, ROW_SIZE, IN_ROW_BLOCK_SIZE):
        offs = (
            row_block_offset
            + tl.arange(0, BLOCK_SIZE) % IN_ROW_BLOCK_SIZE
            + tl.arange(0, BLOCK_SIZE) // IN_ROW_BLOCK_SIZE * ROW_SIZE
        )
        mask = offs < local_size
        scale_offs = (
            row_block_offset // QUANT_BLOCK_SIZE
            + tl.arange(0, QUANT_BLOCKS_PER_BLOCK) % QUANT_BLOCKS_PER_ROW_BLOCK
            + tl.arange(0, QUANT_BLOCKS_PER_BLOCK)
            // QUANT_BLOCKS_PER_ROW_BLOCK
            * QUANT_BLOCKS_PER_ROW
        )
        scale_mask = scale_offs < local_scale_size

        input_mask = mask
        if MASK_EXPERTS:
            input_mask &= tl.broadcast_to(
                p_mask[:, None], (ROWS_PER_BLOCK, IN_ROW_BLOCK_SIZE)
            ).reshape(BLOCK_SIZE)
        m1 = tl.load(m1_ptr + offs, mask=input_mask, other=0)
        m2 = tl.load(m2_ptr + offs, mask=input_mask, other=0)
        if UP_BIAS or GATE_BIAS:
            cols = row_block_offset + tl.arange(0, IN_ROW_BLOCK_SIZE)
            bias_offsets = experts.to(tl.int64)[:, None] * ROW_SIZE + cols[None, :]
            bias_mask = p_mask[:, None] & (cols[None, :] < ROW_SIZE)
        if UP_BIAS:
            bias = tl.load(up_bias_ptr + bias_offsets, bias_mask, other=0).reshape(
                BLOCK_SIZE
            )
            m1 = (m1.to(tl.float32) + bias.to(tl.float32)).to(tl.bfloat16)
        if GATE_BIAS:
            bias = tl.load(gate_bias_ptr + bias_offsets, bias_mask, other=0).reshape(
                BLOCK_SIZE
            )
            m2 = (m2.to(tl.float32) + bias.to(tl.float32)).to(tl.bfloat16)
        m1, m2, dst1, dst2, activation_state = ACTIVATION(m1, m2)
        if SAVE_STATE:
            tl.store(activation_state_ptr + offs, activation_state, mask=mask)

        m1_fp8, m1_scale_inv = _quant_block_to_mxe4m3_kernel(
            m1, mask, QUANT_BLOCK_SIZE, BLOCK_SIZE, _MAX_E4M3_VAL, _MAX_FP32_VAL
        )
        tl.store(m1_out_quant_ptr + offs, m1_fp8, mask=mask)
        tl.store(m1_scale_out_ptr + scale_offs, m1_scale_inv, mask=scale_mask)

        m2_fp8, m2_scale_inv = _quant_block_to_mxe4m3_kernel(
            m2, mask, QUANT_BLOCK_SIZE, BLOCK_SIZE, _MAX_E4M3_VAL, _MAX_FP32_VAL
        )
        tl.store(m2_out_quant_ptr + offs, m2_fp8, mask=mask)
        tl.store(m2_scale_out_ptr + scale_offs, m2_scale_inv, mask=scale_mask)

        dst = (
            dst1.reshape(ROWS_PER_BLOCK, IN_ROW_BLOCK_SIZE)
            * dst2.reshape(ROWS_PER_BLOCK, IN_ROW_BLOCK_SIZE)
            * p
        ).reshape(BLOCK_SIZE)
        dst_fp8, dst_scale_inv = _quant_block_to_mxe4m3_kernel(
            dst, mask, QUANT_BLOCK_SIZE, BLOCK_SIZE, _MAX_E4M3_VAL, _MAX_FP32_VAL
        )

        tl.store(dst_ptr + offs, dst_fp8, mask=mask)
        tl.store(scale_dst_ptr + scale_offs, dst_scale_inv, mask=scale_mask)


@triton.jit
def _swiglu_bwd_kernel(  # noqa: PLR0915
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
    activation_state_ptr,
    experts_ptr,
    ROWS,
    ROW_SIZE: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
    QUANT_BLOCK_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    _MAX_E4M3_VAL: tl.constexpr,
    _MAX_FP32_VAL: tl.constexpr,
    SAVE_STATE: tl.constexpr,
    ACTIVATION: tl.constexpr,
    MASK_EXPERTS: tl.constexpr,
):
    IN_ROW_BLOCK_SIZE: tl.constexpr = BLOCK_SIZE // ROWS_PER_BLOCK
    size = tl.cast(ROWS, tl.int64) * tl.cast(ROW_SIZE, tl.int64)
    QUANT_BLOCKS_PER_ROW: tl.constexpr = ROW_SIZE // QUANT_BLOCK_SIZE
    QUANT_BLOCKS_PER_BLOCK: tl.constexpr = BLOCK_SIZE // QUANT_BLOCK_SIZE
    QUANT_BLOCKS_PER_ROW_BLOCK: tl.constexpr = IN_ROW_BLOCK_SIZE // QUANT_BLOCK_SIZE

    tl.static_assert(IN_ROW_BLOCK_SIZE % QUANT_BLOCK_SIZE == 0)
    scale_size = size // QUANT_BLOCK_SIZE

    pid = tl.program_id(axis=0)
    # Advance data and scale pointers by the large per-CTA base offset to avoid
    # int32 overflow; loop-local offsets are small and remain int32.
    row_start_scalar = pid.to(tl.int64) * ROWS_PER_BLOCK * ROW_SIZE
    m1_fp8_ptr += row_start_scalar
    m2_fp8_ptr += row_start_scalar
    m3_grad_ptr += row_start_scalar
    m1_grad_fp8_ptr += row_start_scalar
    m1_grad_bf16_ptr += row_start_scalar
    m2_grad_fp8_ptr += row_start_scalar
    m2_grad_bf16_ptr += row_start_scalar
    m3_bfp16_ptr += row_start_scalar
    if SAVE_STATE:
        activation_state_ptr += row_start_scalar
    scale_base = pid.to(tl.int64) * ROWS_PER_BLOCK * QUANT_BLOCKS_PER_ROW
    m1_scale_ptr += scale_base
    m2_scale_ptr += scale_base
    m1_grad_scale_ptr += scale_base
    m2_grad_scale_ptr += scale_base
    # Remaining elements / scale-elements in this CTA (fits in int32)
    local_size = size - row_start_scalar
    local_scale_size = scale_size - scale_base

    p_offs = pid * ROWS_PER_BLOCK + tl.arange(0, ROWS_PER_BLOCK)
    p_mask = p_offs < ROWS
    valid_rows = p_mask
    if MASK_EXPERTS:
        valid_rows &= tl.load(experts_ptr + p_offs, p_mask, other=-1) >= 0
    p = tl.load(probs_ptr + p_offs, mask=valid_rows, other=0).reshape(ROWS_PER_BLOCK, 1)

    p_grad = tl.zeros([ROWS_PER_BLOCK], dtype=tl.float32)

    for row_block_offset in range(0, ROW_SIZE, IN_ROW_BLOCK_SIZE):
        offs = (
            row_block_offset
            + tl.arange(0, BLOCK_SIZE) % IN_ROW_BLOCK_SIZE
            + tl.arange(0, BLOCK_SIZE) // IN_ROW_BLOCK_SIZE * ROW_SIZE
        )
        mask = offs < local_size
        scale_offs = (
            row_block_offset // QUANT_BLOCK_SIZE
            + tl.arange(0, QUANT_BLOCKS_PER_BLOCK) % QUANT_BLOCKS_PER_ROW_BLOCK
            + tl.arange(0, QUANT_BLOCKS_PER_BLOCK)
            // QUANT_BLOCKS_PER_ROW_BLOCK
            * QUANT_BLOCKS_PER_ROW
        )
        scale_mask = scale_offs < local_scale_size

        m1_fp8 = tl.load(m1_fp8_ptr + offs, mask=mask)
        m1_scale_inv = tl.load(m1_scale_ptr + scale_offs, mask=scale_mask)
        m1 = _dequant_block_from_mxe4m3_kernel(
            m1_fp8, m1_scale_inv, QUANT_BLOCK_SIZE, BLOCK_SIZE, tl.float32
        ).reshape(ROWS_PER_BLOCK, IN_ROW_BLOCK_SIZE)

        m2_fp8 = tl.load(m2_fp8_ptr + offs, mask=mask)
        m2_scale_inv = tl.load(m2_scale_ptr + scale_offs, mask=scale_mask)
        m2 = _dequant_block_from_mxe4m3_kernel(
            m2_fp8, m2_scale_inv, QUANT_BLOCK_SIZE, BLOCK_SIZE, tl.float32
        ).reshape(ROWS_PER_BLOCK, IN_ROW_BLOCK_SIZE)

        if SAVE_STATE:
            activation_state = tl.load(activation_state_ptr + offs, mask=mask).reshape(
                ROWS_PER_BLOCK, IN_ROW_BLOCK_SIZE
            )
        else:
            activation_state = 0
        hidden, d_m1, d_m2 = ACTIVATION(m1, m2, activation_state)

        m3 = hidden * p
        tl.store(m3_bfp16_ptr + offs, m3.reshape(BLOCK_SIZE), mask=mask)

        grad_mask = mask
        if MASK_EXPERTS:
            grad_mask &= tl.broadcast_to(
                valid_rows[:, None], (ROWS_PER_BLOCK, IN_ROW_BLOCK_SIZE)
            ).reshape(BLOCK_SIZE)
        m3_grad = tl.load(m3_grad_ptr + offs, mask=grad_mask, other=0)
        m3_grad = m3_grad.to(tl.float32).reshape(ROWS_PER_BLOCK, IN_ROW_BLOCK_SIZE)

        p_grad += tl.sum(hidden * m3_grad, axis=1)

        m2_grad = d_m2 * m3_grad * p
        m2_grad_fp8, m2_grad_scale_inv = _quant_block_to_mxe4m3_kernel(
            m2_grad.reshape(BLOCK_SIZE),
            mask,
            QUANT_BLOCK_SIZE,
            BLOCK_SIZE,
            _MAX_E4M3_VAL,
            _MAX_FP32_VAL,
        )
        tl.store(m2_grad_fp8_ptr + offs, m2_grad_fp8, mask=mask)
        tl.store(m2_grad_scale_ptr + scale_offs, m2_grad_scale_inv, mask=scale_mask)
        tl.store(m2_grad_bf16_ptr + offs, m2_grad.reshape(BLOCK_SIZE), mask=mask)

        m1_grad = d_m1 * m3_grad * p
        m1_grad_fp8, m1_grad_scale_inv = _quant_block_to_mxe4m3_kernel(
            m1_grad.reshape(BLOCK_SIZE),
            mask,
            QUANT_BLOCK_SIZE,
            BLOCK_SIZE,
            _MAX_E4M3_VAL,
            _MAX_FP32_VAL,
        )
        tl.store(m1_grad_fp8_ptr + offs, m1_grad_fp8, mask=mask)
        tl.store(m1_grad_scale_ptr + scale_offs, m1_grad_scale_inv, mask=scale_mask)
        tl.store(m1_grad_bf16_ptr + offs, m1_grad.reshape(BLOCK_SIZE), mask=mask)

    tl.store(probs_grad_ptr + p_offs, p_grad, mask=p_mask)


# Bind callbacks inside Triton; Inductor cannot serialize JITFunction launch arguments.
@triton.jit
def _silu_fwd_kernel(
    m1_ptr,
    m2_ptr,
    probs_ptr,
    m1_out_quant_ptr,
    m1_scale_out_ptr,
    m2_out_quant_ptr,
    m2_scale_out_ptr,
    dst_ptr,
    scale_dst_ptr,
    ROWS,
    ROW_SIZE: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
    QUANT_BLOCK_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    _MAX_E4M3_VAL: tl.constexpr,
    _MAX_FP32_VAL: tl.constexpr,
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
        None,
        None,
        None,
        None,
        ROWS=ROWS,
        ROW_SIZE=ROW_SIZE,
        ROWS_PER_BLOCK=ROWS_PER_BLOCK,
        QUANT_BLOCK_SIZE=QUANT_BLOCK_SIZE,
        BLOCK_SIZE=BLOCK_SIZE,
        _MAX_E4M3_VAL=_MAX_E4M3_VAL,
        _MAX_FP32_VAL=_MAX_FP32_VAL,
        SAVE_STATE=False,
        ACTIVATION=_silu_forward,
        UP_BIAS=False,
        GATE_BIAS=False,
        MASK_EXPERTS=False,
    )


@triton.jit
def _silu_bwd_kernel(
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
    ROWS,
    ROW_SIZE: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
    QUANT_BLOCK_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    _MAX_E4M3_VAL: tl.constexpr,
    _MAX_FP32_VAL: tl.constexpr,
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
        None,
        None,
        ROWS=ROWS,
        ROW_SIZE=ROW_SIZE,
        ROWS_PER_BLOCK=ROWS_PER_BLOCK,
        QUANT_BLOCK_SIZE=QUANT_BLOCK_SIZE,
        BLOCK_SIZE=BLOCK_SIZE,
        _MAX_E4M3_VAL=_MAX_E4M3_VAL,
        _MAX_FP32_VAL=_MAX_FP32_VAL,
        SAVE_STATE=False,
        ACTIVATION=_silu_backward,
        MASK_EXPERTS=False,
    )


@triton_op(
    "ydt::fp8.swiglu_fwd",
    mutates_args=(
        "m1_fp8_out",
        "m1_scale_out",
        "m2_fp8_out",
        "m2_scale_out",
        "dst",
        "dst_scale_ptr",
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

    def grid(meta):
        return (triton.cdiv(m1.shape[0], meta["ROWS_PER_BLOCK"]),)

    wrap_triton(_silu_fwd_kernel)[grid](
        m1,
        m2,
        probs,
        m1_fp8_out,
        m1_scale_out,
        m2_fp8_out,
        m2_scale_out,
        dst,
        dst_scale_ptr,
        ROWS=m1.shape[0],
        ROW_SIZE=m1.shape[-1],
        ROWS_PER_BLOCK=rows_per_block,
        BLOCK_SIZE=block_size,
        QUANT_BLOCK_SIZE=quant_block_size,
        _MAX_E4M3_VAL=_MAX_E4M3_VAL,
        _MAX_FP32_VAL=_MAX_FP32_VAL,
    )


@triton_op(
    "ydt::fp8.swiglu_bwd",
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

    def grid(meta):
        return (triton.cdiv(m1_fp8.shape[0], meta["ROWS_PER_BLOCK"]),)

    wrap_triton(_silu_bwd_kernel)[grid](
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
        ROWS=m1_fp8.shape[0],
        ROW_SIZE=m1_fp8.shape[-1],
        ROWS_PER_BLOCK=rows_per_block,
        BLOCK_SIZE=block_size,
        QUANT_BLOCK_SIZE=quant_block_size,
        _MAX_E4M3_VAL=_MAX_E4M3_VAL,
        _MAX_FP32_VAL=_MAX_FP32_VAL,
    )


class SwiGLU:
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
        assert not parameters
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
        )
        return ()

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
        assert not saved_tensors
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
        )
        return ()
