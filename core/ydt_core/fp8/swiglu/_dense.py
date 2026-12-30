# ruff: noqa: N806, PLR2004, N803
# mypy: disable-error-code="misc,no-untyped-def,no-untyped-call,no-redef"

import sys

import deep_gemm as dg  # type: ignore[import-untyped]
import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from ydt_core.fp8.quantization.blockwise import compute_scale_from_amax
from ydt_core.fp8.tensor import (
    ACTIVATION_QUANT_SIZE,
    WEIGHT_QUANT_SIZE,
    FP8BlockwiseTensor,
)

from ._common import (
    _MAX_E4M3_VAL,
    _MAX_FP32_VAL,
)


@triton.jit
def _dequant_swiglu_quant_kernel(
    m1_ptr,
    scale1_ptr,
    m3_ptr,
    scale3_ptr,
    dst_ptr,
    scale_dst_ptr,
    size,
    QUANT_BLOCK_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    _MAX_E4M3_VAL: tl.constexpr,
    _MAX_FP32_VAL: tl.constexpr,
):
    tl.static_assert(BLOCK_SIZE % QUANT_BLOCK_SIZE == 0)
    QUANT_BLOCKS_PER_BLOCK: tl.constexpr = BLOCK_SIZE // QUANT_BLOCK_SIZE
    tl.device_assert(size % QUANT_BLOCK_SIZE == 0)
    scale_size = size // QUANT_BLOCK_SIZE

    pid = tl.program_id(axis=0)
    # Advance data pointers by the large block-start offset (avoids int32 overflow);
    # local arange is small and stays int32.
    offs_base = pid.to(tl.int64) * BLOCK_SIZE
    m1_ptr += offs_base
    m3_ptr += offs_base
    dst_ptr += offs_base
    local_offs = tl.arange(0, BLOCK_SIZE)
    mask = local_offs < (size - offs_base)
    scale_offs = pid * QUANT_BLOCKS_PER_BLOCK + tl.arange(0, QUANT_BLOCKS_PER_BLOCK)
    scale_mask = scale_offs < scale_size

    m1 = tl.load(m1_ptr + local_offs, mask=mask)
    m1 = m1.to(tl.float32)
    m1 = tl.reshape(m1, (QUANT_BLOCKS_PER_BLOCK, QUANT_BLOCK_SIZE))
    scale1 = tl.load(scale1_ptr + scale_offs, mask=scale_mask)
    scale1 = tl.expand_dims(scale1, 1)
    dst1 = m1 * scale1
    dst1 = dst1 * tl.sigmoid(dst1)

    m3 = tl.load(m3_ptr + local_offs, mask=mask)
    m3 = m3.to(tl.float32)
    m3 = tl.reshape(m3, (QUANT_BLOCKS_PER_BLOCK, QUANT_BLOCK_SIZE))
    scale3 = tl.load(scale3_ptr + scale_offs, mask=scale_mask)
    scale3 = tl.expand_dims(scale3, 1)
    dst3 = m3 * scale3

    src = dst1 * dst3
    amax = tl.max(tl.abs(src), axis=1)
    scale = compute_scale_from_amax(amax, _MAX_E4M3_VAL, _MAX_FP32_VAL)
    scale_inv = 1.0 / scale
    dst = src * tl.expand_dims(scale, 1)
    dst = tl.reshape(dst, (BLOCK_SIZE,))
    dst = dst.to(dst_ptr.dtype.element_ty)

    tl.store(dst_ptr + local_offs, dst, mask=mask)
    tl.store(scale_dst_ptr + scale_offs, scale_inv, mask=scale_mask)


@triton_op("ydt::fp8.dequant_swiglu_quant", mutates_args=("dst", "dst_scale_ptr"))
def dequant_swiglu_quant(
    m1: torch.Tensor,
    scale1: torch.Tensor,
    m3: torch.Tensor,
    scale3: torch.Tensor,
    dst: torch.Tensor,
    dst_scale_ptr: torch.Tensor,
    quant_block_size: int,
    block_size: int = 1024,
) -> None:
    assert m1.is_contiguous()
    assert m3.is_contiguous()
    assert scale1.is_contiguous()
    assert scale3.is_contiguous()
    assert dst.is_contiguous()

    assert block_size % quant_block_size == 0

    assert m1.size(-1) % quant_block_size == 0
    assert m1.numel() // quant_block_size == scale1.numel()
    assert m3.size(-1) % quant_block_size == 0
    assert m3.numel() // quant_block_size == scale3.numel()
    assert dst.size() == m1.size() == m3.size()

    assert m1.dtype == m3.dtype == torch.float8_e4m3fn
    assert scale1.dtype == scale3.dtype == torch.float32

    def grid(meta):
        return (triton.cdiv(m1.numel(), meta["BLOCK_SIZE"]),)

    wrap_triton(_dequant_swiglu_quant_kernel)[grid](
        m1,
        scale1,
        m3,
        scale3,
        dst,
        dst_scale_ptr,
        size=m1.numel(),
        BLOCK_SIZE=block_size,
        QUANT_BLOCK_SIZE=quant_block_size,
        _MAX_E4M3_VAL=_MAX_E4M3_VAL,
        _MAX_FP32_VAL=_MAX_FP32_VAL,
    )


@triton.jit
def _dequant_swiglu_kernel(
    m1_ptr,
    scale1_ptr,
    m3_ptr,
    scale3_ptr,
    dst_ptr,
    size,
    QUANT_BLOCK_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    tl.static_assert(BLOCK_SIZE % QUANT_BLOCK_SIZE == 0)
    QUANT_BLOCKS_PER_BLOCK: tl.constexpr = BLOCK_SIZE // QUANT_BLOCK_SIZE
    tl.device_assert(size % QUANT_BLOCK_SIZE == 0)
    scale_size = size // QUANT_BLOCK_SIZE

    pid = tl.program_id(axis=0)
    # Advance data pointers by the large block-start offset (avoids int32 overflow);
    # local arange is small and stays int32.
    offs_base = pid.to(tl.int64) * BLOCK_SIZE
    m1_ptr += offs_base
    m3_ptr += offs_base
    dst_ptr += offs_base
    local_offs = tl.arange(0, BLOCK_SIZE)
    mask = local_offs < (size - offs_base)
    scale_offs = pid * QUANT_BLOCKS_PER_BLOCK + tl.arange(0, QUANT_BLOCKS_PER_BLOCK)
    scale_mask = scale_offs < scale_size

    m1 = tl.load(m1_ptr + local_offs, mask=mask)
    m1 = m1.to(tl.float32)
    m1 = tl.reshape(m1, (QUANT_BLOCKS_PER_BLOCK, QUANT_BLOCK_SIZE))
    scale1 = tl.load(scale1_ptr + scale_offs, mask=scale_mask)
    scale1 = tl.expand_dims(scale1, 1)
    dst1 = m1 * scale1
    dst1 = dst1 * tl.sigmoid(dst1)

    m3 = tl.load(m3_ptr + local_offs, mask=mask)
    m3 = m3.to(tl.float32)
    m3 = tl.reshape(m3, (QUANT_BLOCKS_PER_BLOCK, QUANT_BLOCK_SIZE))
    scale3 = tl.load(scale3_ptr + scale_offs, mask=scale_mask)
    scale3 = tl.expand_dims(scale3, 1)
    dst3 = m3 * scale3

    dst = tl.reshape(dst1 * dst3, (BLOCK_SIZE,))
    tl.store(dst_ptr + local_offs, dst, mask=mask)


@triton_op("ydt::fp8.dequant_swiglu", mutates_args=("dst",))
def dequant_swiglu(
    m1: torch.Tensor,
    scale1: torch.Tensor,
    m3: torch.Tensor,
    scale3: torch.Tensor,
    dst: torch.Tensor,
    quant_block_size: int,
    block_size: int = 1024,
) -> None:
    assert m1.is_contiguous()
    assert m3.is_contiguous()
    assert scale1.is_contiguous()
    assert scale3.is_contiguous()
    assert dst.is_contiguous()

    assert block_size % quant_block_size == 0

    assert m1.size(-1) % quant_block_size == 0
    assert m1.numel() // quant_block_size == scale1.numel()
    assert m3.size(-1) % quant_block_size == 0
    assert m3.numel() // quant_block_size == scale3.numel()
    assert dst.size() == m1.size() == m3.size()

    assert m1.dtype == m3.dtype == torch.float8_e4m3fn
    assert scale1.dtype == scale3.dtype == torch.float32

    def grid(meta):
        return (triton.cdiv(m1.numel(), meta["BLOCK_SIZE"]),)

    wrap_triton(_dequant_swiglu_kernel)[grid](
        m1,
        scale1,
        m3,
        scale3,
        dst,
        size=m1.numel(),
        BLOCK_SIZE=block_size,
        QUANT_BLOCK_SIZE=quant_block_size,
    )


def is_hip() -> bool:
    return torch.version.hip is not None


def calculate_settings(n: int) -> tuple[int, int]:
    # reference: https://github.com/unslothai/unsloth/blob/fd753fed99ed5f10ef8a9b7139588d9de9ddecfb/unsloth/kernels/utils.py#L43

    MAX_FUSED_SIZE = 65536
    BLOCK_SIZE = triton.next_power_of_2(n)
    if BLOCK_SIZE > MAX_FUSED_SIZE:
        raise RuntimeError(
            f"Cannot launch Triton kernel since n = {n} exceeds the recommended Triton blocksize = {MAX_FUSED_SIZE}."
        )

    num_warps = 4
    if BLOCK_SIZE >= 32768:
        num_warps = 32 if not is_hip() else 16
    elif BLOCK_SIZE >= 8192:
        num_warps = 16
    elif BLOCK_SIZE >= 2048:
        num_warps = 8
    return BLOCK_SIZE, num_warps


@triton.jit
def _swiglu_bf16_backward_kernel(
    grad_ptr,
    inter_ptr,
    gate_ptr,
    stride,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    program_id = tl.program_id(0).to(tl.int64)

    # locate start index
    grad_ptr += program_id * stride
    inter_ptr += program_id * stride
    gate_ptr += program_id * stride

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    dc_row = tl.load(grad_ptr + col_offsets, mask=mask, other=0)
    # sigmoid requires type float32
    a_row = tl.load(inter_ptr + col_offsets, mask=mask, other=0).to(tl.float32)
    b_row = tl.load(gate_ptr + col_offsets, mask=mask, other=0)

    # recomputation to save memory
    sig_a = tl.sigmoid(a_row)
    silu_a = a_row * sig_a
    db_row = dc_row * silu_a
    da_row = dc_row * (silu_a * (1 - sig_a) + sig_a) * b_row

    tl.store(inter_ptr + col_offsets, da_row, mask=mask)
    tl.store(gate_ptr + col_offsets, db_row, mask=mask)


@triton_op("ydt::fp8.swiglu_bf16_backward", mutates_args=("inter", "gate"))
def _swiglu_bf16_backward(
    inter: torch.Tensor, gate: torch.Tensor, grad: torch.Tensor
) -> None:
    ori_shape = grad.shape
    n_cols = ori_shape[-1]
    grad = grad.view(-1, n_cols)
    n_rows = grad.shape[0]

    BLOCK_SIZE, num_warps = calculate_settings(n_cols)

    wrap_triton(_swiglu_bf16_backward_kernel)[(n_rows,)](
        grad,
        inter,
        gate,
        grad.stride(-2),
        n_cols=n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )


def swiglu_bf16_backward(
    inter: torch.Tensor, gate: torch.Tensor, grad: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_shape = grad.shape

    torch.ops.ydt.fp8.swiglu_bf16_backward(
        inter=inter,
        gate=gate,
        grad=grad,
    )

    return inter.view(*orig_shape), gate.view(*orig_shape)


@torch.compiler.disable()
def fp8_fp8_bf16_gemm(a: FP8BlockwiseTensor, b: FP8BlockwiseTensor) -> torch.Tensor:
    m, _ = a.shape
    n, _ = b.shape
    out = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
    dg.fp8_gemm_nt((a._data, a._scale), (b._data, b._scale), out)
    return out


def fp8_fp8_fp8_silu_fwd(
    inter: FP8BlockwiseTensor,
    gate: FP8BlockwiseTensor,
    quant_block_size: int,
) -> FP8BlockwiseTensor:
    device = inter.device
    silu_out_e4m3 = torch.empty(inter.shape, dtype=torch.float8_e4m3fn, device=device)

    assert silu_out_e4m3.shape[1] % quant_block_size == 0
    silu_out_scale = torch.empty(
        (silu_out_e4m3.shape[0], silu_out_e4m3.shape[1] // quant_block_size),
        dtype=torch.float32,
        device=device,
    )
    dequant_swiglu_quant(
        inter._data,
        inter._scale,
        gate._data,
        gate._scale,
        silu_out_e4m3,
        silu_out_scale,
        quant_block_size=ACTIVATION_QUANT_SIZE[1],
    )
    return FP8BlockwiseTensor(
        silu_out_e4m3,
        silu_out_scale,
        quant_block_size=(1, quant_block_size),
        grad_dtype=None,
    )


def fp8_fp8_bf16_silu_fwd(
    inter: FP8BlockwiseTensor, gate: FP8BlockwiseTensor
) -> torch.Tensor:
    out = torch.empty(inter.shape, device=inter.device, dtype=torch.bfloat16)
    dequant_swiglu(
        inter._data,
        inter._scale,
        gate._data,
        gate._scale,
        out,
        quant_block_size=ACTIVATION_QUANT_SIZE[1],
    )
    return out


def bf16_bf16_fp8_silu_bwd(
    inter: torch.Tensor, gate: torch.Tensor, grad: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, FP8BlockwiseTensor, FP8BlockwiseTensor]:
    inter_grad, gate_grad = swiglu_bf16_backward(inter, gate, grad)
    return (
        inter_grad,
        gate_grad,
        FP8BlockwiseTensor.to_activations(inter),
        FP8BlockwiseTensor.to_activations(gate),
    )


def transpose(x: FP8BlockwiseTensor) -> FP8BlockwiseTensor:
    assert x.dim() == 2, "Tensor must be 2-dimensional"
    assert x._quant_block_size[0] == x._quant_block_size[1], (
        "Quant block size must be square"
    )
    return FP8BlockwiseTensor(
        x._data.T.contiguous(),
        x._scale.T.contiguous(),
        quant_block_size=(x._quant_block_size[1], x._quant_block_size[0]),
        grad_dtype=x._grad_dtype,
    )


def assert_single_owner(x: torch.Tensor) -> None:
    assert isinstance(x, torch.Tensor), "Object must be a tensor"
    assert sys.getrefcount(x) <= 3, (
        f"Object must have a single owner, but got {sys.getrefcount(x)}"
    )


class SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: FP8BlockwiseTensor,
        up_proj: FP8BlockwiseTensor,
        gate_proj: FP8BlockwiseTensor,
        down_proj: FP8BlockwiseTensor,
        use_fp8_bwd: bool,
    ) -> torch.Tensor:
        inter = fp8_fp8_bf16_gemm(x, up_proj)
        inter = FP8BlockwiseTensor.to_activations(inter)

        gate = fp8_fp8_bf16_gemm(x, gate_proj)
        gate = FP8BlockwiseTensor.to_activations(gate)

        silu_out = fp8_fp8_fp8_silu_fwd(
            inter, gate, quant_block_size=ACTIVATION_QUANT_SIZE[1]
        )

        out = fp8_fp8_bf16_gemm(silu_out, down_proj)

        ctx.save_for_backward(x, up_proj, gate_proj, down_proj, inter, gate)
        ctx.use_fp8_bwd = use_fp8_bwd

        return out  # type: ignore[no-any-return]

    @staticmethod
    def backward(ctx, grad_bf16: torch.Tensor):  # noqa: PLR0915
        x, up_proj, gate_proj, down_proj, inter, gate = ctx.saved_tensors

        x: FP8BlockwiseTensor
        up_proj: FP8BlockwiseTensor
        gate_proj: FP8BlockwiseTensor
        down_proj: FP8BlockwiseTensor
        inter: FP8BlockwiseTensor
        gate: FP8BlockwiseTensor

        down_proj_grad = grad_bf16.T @ fp8_fp8_bf16_silu_fwd(inter, gate)

        inter = inter.to_dtype(torch.bfloat16)
        gate = gate.to_dtype(torch.bfloat16)

        if ctx.use_fp8_bwd:
            grad_fp8 = FP8BlockwiseTensor.to_activations(grad_bf16.contiguous())
            down_proj = transpose(down_proj)

            sw_grad = fp8_fp8_bf16_gemm(grad_fp8, down_proj)

            assert_single_owner(grad_fp8)
            assert_single_owner(down_proj)
            del grad_fp8
            del down_proj

            inter_grad_bf16, gate_grad_bf16, inter_grad_fp8, gate_grad_fp8 = (
                bf16_bf16_fp8_silu_bwd(inter, gate, sw_grad)
            )

            assert_single_owner(sw_grad)
            del sw_grad

            up_proj_t = transpose(up_proj)
            gate_proj_t = transpose(gate_proj)

            x_grad = fp8_fp8_bf16_gemm(inter_grad_fp8, up_proj_t)
            x_grad += fp8_fp8_bf16_gemm(gate_grad_fp8, gate_proj_t)

            assert_single_owner(inter_grad_fp8)
            assert_single_owner(gate_grad_fp8)
            assert_single_owner(up_proj_t)
            assert_single_owner(gate_proj_t)
            del inter_grad_fp8
            del gate_grad_fp8
            del up_proj_t
            del gate_proj_t
        else:
            down_proj: torch.Tensor = down_proj.to_dtype(torch.bfloat16)
            sw_grad = grad_bf16 @ down_proj

            assert_single_owner(down_proj)
            del down_proj

            inter_grad_bf16, gate_grad_bf16 = swiglu_bf16_backward(inter, gate, sw_grad)

            assert_single_owner(sw_grad)
            del sw_grad

            up_proj: torch.Tensor = up_proj.to_dtype(torch.bfloat16)

            x_grad = inter_grad_bf16 @ up_proj

            assert_single_owner(up_proj)
            del up_proj

            gate_proj: torch.Tensor = gate_proj.to_dtype(torch.bfloat16)
            x_grad.addmm_(gate_grad_bf16, gate_proj)

            assert_single_owner(gate_proj)
            del gate_proj

        x = x.to_dtype(torch.bfloat16)

        up_proj_grad = inter_grad_bf16.T @ x
        gate_proj_grad = gate_grad_bf16.T @ x
        return x_grad, up_proj_grad, gate_proj_grad, down_proj_grad, None


def quant_maybe(
    x: torch.Tensor | FP8BlockwiseTensor, quant_block_size: tuple[int, int]
) -> FP8BlockwiseTensor:
    if isinstance(x, FP8BlockwiseTensor):
        assert x._quant_block_size == quant_block_size
        return x

    if quant_block_size == ACTIVATION_QUANT_SIZE:
        return FP8BlockwiseTensor.to_activations(x)
    assert quant_block_size == WEIGHT_QUANT_SIZE
    return FP8BlockwiseTensor.to_weights(x)


def swiglu(
    x: torch.Tensor | FP8BlockwiseTensor,
    up_proj: torch.Tensor | FP8BlockwiseTensor,
    gate: torch.Tensor | FP8BlockwiseTensor,
    down_proj: torch.Tensor | FP8BlockwiseTensor,
    use_fp8_bwd: bool = False,
) -> torch.Tensor:
    """Run FP8 SwiGLU block: up-proj + gate-proj -> SwiGLU -> down-proj.

    Accepts either dense tensors or pre-quantized ``FP8BlockwiseTensor``
    inputs/projections. Dense inputs are quantized internally using package
    defaults:
    - activations: ``ACTIVATION_QUANT_SIZE``
    - weights: ``WEIGHT_QUANT_SIZE``

    Args:
        x: Input activations of shape ``(tokens, hidden_size)``.
        up_proj: Up projection matrix.
        gate: Gate projection matrix.
        down_proj: Down projection matrix.
        use_fp8_bwd: If ``True``, uses FP8-heavy backward path to reduce memory
            traffic; otherwise uses bf16-centric backward.

    Returns:
        Output tensor in bf16.
    """
    x = quant_maybe(x, ACTIVATION_QUANT_SIZE)
    up_proj = quant_maybe(up_proj, WEIGHT_QUANT_SIZE)
    gate = quant_maybe(gate, WEIGHT_QUANT_SIZE)
    down_proj = quant_maybe(down_proj, WEIGHT_QUANT_SIZE)

    return SwiGLU.apply(x, up_proj, gate, down_proj, use_fp8_bwd)  # type: ignore
