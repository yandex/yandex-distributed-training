# ruff: noqa: PLR2004
# mypy: disable-error-code="no-untyped-def,misc,no-untyped-call"

import deep_gemm as dg  # type: ignore[import-untyped]
import torch
from torch.library import triton_op

from ydt_core.fp8.quantization import dequant
from ydt_core.fp8.tensor import (
    ACTIVATION_QUANT_SIZE,
    WEIGHT_QUANT_SIZE,
    FP8BlockwiseTensor,
)
from ydt_core.fp8.transpose import transpose_contiguous_into

from ._activation import SwiGLU
from ._common import TMA_ALIGN


@triton_op("ydt::fp8.transpose_contiguous", mutates_args=("out",))
def _transpose_contiguous(inp: torch.Tensor, out: torch.Tensor) -> None:
    transpose_contiguous_into(inp, out)


def transpose_contiguous(
    inp: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    assert inp.ndim >= 2

    if out is None:
        out = torch.empty(
            (*inp.shape[:-2], inp.shape[-1], inp.shape[-2]),
            dtype=inp.dtype,
            device=inp.device,
        )

    _transpose_contiguous(inp=inp, out=out)
    return out


@torch.compiler.disable()
def fp8_ggemm(
    a: FP8BlockwiseTensor,
    b: FP8BlockwiseTensor,
    moe_indices: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    transpose_b: bool = True,
) -> torch.Tensor:
    assert isinstance(a, FP8BlockwiseTensor)
    assert isinstance(b, FP8BlockwiseTensor)

    output_shape = (a.shape[0], b.shape[1] if transpose_b else b.shape[2])
    if out is None:
        out = torch.empty(output_shape, device=a.device, dtype=torch.bfloat16)

    assert out.is_contiguous()
    assert out.shape == output_shape

    gemm = (
        dg.m_grouped_fp8_gemm_nt_contiguous
        if transpose_b
        else dg.m_grouped_fp8_gemm_nn_contiguous
    )
    gemm(
        (a._data, a._scale),
        (b._data, b._scale),
        out,
        moe_indices,
    )
    return out


def _supports_fp8_nn(device: torch.device) -> bool:
    # DeepGEMM's Hopper FP8 kernels require K-major weights; Blackwell accepts NN.
    return torch.cuda.get_device_capability(device)[0] == 10


def empty_like(x: FP8BlockwiseTensor) -> FP8BlockwiseTensor:
    return FP8BlockwiseTensor(
        torch.empty_like(x._data),
        torch.empty_like(x._scale),
        quant_block_size=x._quant_block_size,
        grad_dtype=x._grad_dtype,
    )


def transpose(x: FP8BlockwiseTensor) -> FP8BlockwiseTensor:
    assert x._quant_block_size[0] == x._quant_block_size[1], (
        "Quant block size must be square"
    )
    return FP8BlockwiseTensor(
        transpose_contiguous(x._data),
        transpose_contiguous(x._scale),
        quant_block_size=(x._quant_block_size[1], x._quant_block_size[0]),
        grad_dtype=x._grad_dtype,
    )


class Fp8MoeSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: FP8BlockwiseTensor,
        up_proj: FP8BlockwiseTensor,
        gate_proj: FP8BlockwiseTensor,
        down_proj: FP8BlockwiseTensor,
        probs: torch.Tensor,
        batch_sizes: torch.Tensor,
        aligned_batch_sizes: torch.Tensor,
        moe_indices: torch.Tensor,
        activation: type[SwiGLU],
        *activation_parameters: torch.Tensor | None,
    ):
        inter_bf16 = fp8_ggemm(x, up_proj, moe_indices)
        gate_bf16 = fp8_ggemm(x, gate_proj, moe_indices)

        assert inter_bf16.shape[1] % ACTIVATION_QUANT_SIZE[1] == 0
        scale_shape = (
            inter_bf16.shape[0],
            inter_bf16.shape[1] // ACTIVATION_QUANT_SIZE[1],
        )

        inter = FP8BlockwiseTensor(
            torch.empty_like(inter_bf16, dtype=torch.float8_e4m3fn),
            torch.empty(scale_shape, dtype=torch.float32, device=inter_bf16.device),
            quant_block_size=ACTIVATION_QUANT_SIZE,
            grad_dtype=None,
        )

        gate = empty_like(inter)
        silu_out = empty_like(inter)
        ctx.activation = activation
        ctx.swiglu_block_size = 512 if inter_bf16.shape[1] % 256 else 1024
        activation_state = activation.forward(
            inter_bf16,
            gate_bf16,
            probs,
            inter,
            gate,
            silu_out,
            moe_indices,
            ctx.swiglu_block_size,
            up_proj.shape[0],
            *activation_parameters,
        )

        out = fp8_ggemm(silu_out, down_proj, moe_indices)

        ctx.save_for_backward(
            x,
            up_proj,
            gate_proj,
            down_proj,
            inter,
            gate,
            probs,
            aligned_batch_sizes,
            moe_indices,
            *activation_state,
        )

        return out

    @staticmethod
    def backward(ctx, grad_bf16):
        (
            x,
            up_proj,
            gate_proj,
            down_proj,
            inter,
            gate,
            probs,
            aligned_batch_sizes,
            moe_indices,
            *activation_state,
        ) = ctx.saved_tensors

        assert grad_bf16.dtype == torch.bfloat16

        grad_bf16 = grad_bf16.contiguous()

        num_experts, intermediate_size, hidden_size = up_proj.shape
        seq_len, _ = x.shape

        grad = FP8BlockwiseTensor.to_activations(grad_bf16)

        use_nn_gemm = _supports_fp8_nn(x.device)
        down_proj_t = None if use_nn_gemm else transpose(down_proj)

        silu_grad_bf16 = fp8_ggemm(
            grad,
            down_proj_t if down_proj_t is not None else down_proj,
            moe_indices,
            transpose_b=not use_nn_gemm,
        )

        # reuse buffer if possible
        if hidden_size >= intermediate_size * 2:
            scale_intermediate_size = intermediate_size // 128

            silu_activation_buffer = grad._data.reshape(-1)
            inter_grad_e4m3 = silu_activation_buffer[
                : intermediate_size * seq_len
            ].reshape(seq_len, intermediate_size)
            gate_grad_e4m3 = silu_activation_buffer[
                intermediate_size * seq_len : intermediate_size * seq_len * 2
            ].reshape(seq_len, intermediate_size)
            silu_scale_buffer = grad._scale.T.reshape(-1)
            inter_grad_scale = silu_scale_buffer[
                : scale_intermediate_size * seq_len
            ].reshape(seq_len, scale_intermediate_size)
            gate_grad_scale = silu_scale_buffer[
                scale_intermediate_size * seq_len : scale_intermediate_size
                * seq_len
                * 2
            ].reshape(seq_len, scale_intermediate_size)
        else:
            inter_grad_e4m3 = torch.empty_like(gate._data)
            gate_grad_e4m3 = torch.empty_like(gate._data)
            inter_grad_scale = torch.empty_like(gate._scale)
            gate_grad_scale = torch.empty_like(gate._scale)

        # We can later reuse this buffer for grad-d
        reuse_grad_d_activation = intermediate_size * 3 >= hidden_size
        activation_buffer = torch.empty(
            seq_len * intermediate_size * 3, dtype=torch.bfloat16, device=x.device
        )
        inter_grad_bf16 = activation_buffer[: intermediate_size * seq_len].reshape(
            seq_len, intermediate_size
        )
        gate_grad_bf16 = activation_buffer[
            intermediate_size * seq_len : intermediate_size * seq_len * 2
        ].reshape(seq_len, intermediate_size)
        silu_out_bf16 = activation_buffer[intermediate_size * seq_len * 2 :].reshape(
            seq_len, intermediate_size
        )

        prob_grad = torch.empty_like(probs)

        grad_offs = aligned_batch_sizes.cumsum(0, dtype=torch.int32)
        activation_gradients = ctx.activation.backward(
            inter,
            gate,
            silu_grad_bf16,
            probs,
            inter_grad_e4m3,
            inter_grad_scale,
            inter_grad_bf16,
            gate_grad_e4m3,
            gate_grad_scale,
            gate_grad_bf16,
            silu_out_bf16,
            prob_grad,
            moe_indices,
            grad_offs,
            ctx.swiglu_block_size,
            activation_state,
        )

        down_proj_grad_bf16 = torch.nn.functional.grouped_mm(
            grad_bf16.T, silu_out_bf16, offs=grad_offs
        )
        x_bf16 = dequant(
            x._data, x._scale, quant_block_size=ACTIVATION_QUANT_SIZE, dst=grad_bf16
        )
        up_proj_grad_bf16 = torch.nn.functional.grouped_mm(
            inter_grad_bf16.T, x_bf16, offs=grad_offs
        )
        gate_proj_grad_bf16 = torch.nn.functional.grouped_mm(
            gate_grad_bf16.T, x_bf16, offs=grad_offs
        )

        if down_proj_t is not None:
            _, scale_intermediate, scale_hidden_size = up_proj._scale.shape
            up_proj_e4m3_t = down_proj_t._data.reshape(
                num_experts, hidden_size, intermediate_size
            )
            up_proj_scale_t = down_proj_t._scale.reshape(
                num_experts, scale_hidden_size, scale_intermediate
            )
            transpose_contiguous(up_proj._data, out=up_proj_e4m3_t)
            transpose_contiguous(up_proj._scale, out=up_proj_scale_t)
            up_proj = FP8BlockwiseTensor(
                up_proj_e4m3_t,
                up_proj_scale_t,
                quant_block_size=WEIGHT_QUANT_SIZE,
                grad_dtype=None,
            )

        x_grad_inter_bf16 = fp8_ggemm(
            FP8BlockwiseTensor(
                inter_grad_e4m3,
                inter_grad_scale,
                quant_block_size=ACTIVATION_QUANT_SIZE,
                grad_dtype=None,
            ),
            up_proj,
            moe_indices,
            out=x_bf16,
            transpose_b=not use_nn_gemm,
        )

        if down_proj_t is not None:
            gate_proj = FP8BlockwiseTensor(
                transpose_contiguous(gate_proj._data, out=up_proj_e4m3_t),
                transpose_contiguous(gate_proj._scale, out=up_proj_scale_t),
                quant_block_size=WEIGHT_QUANT_SIZE,
                grad_dtype=None,
            )

        x_grad_gate_bf16 = fp8_ggemm(
            FP8BlockwiseTensor(
                gate_grad_e4m3,
                gate_grad_scale,
                quant_block_size=ACTIVATION_QUANT_SIZE,
                grad_dtype=None,
            ),
            gate_proj,
            moe_indices,
            out=activation_buffer[: hidden_size * seq_len].reshape(seq_len, hidden_size)
            if reuse_grad_d_activation
            else None,
            transpose_b=not use_nn_gemm,
        )
        x_grad_inter_bf16.add_(x_grad_gate_bf16)
        x_grad_bf16 = x_grad_inter_bf16

        return (
            x_grad_bf16,
            up_proj_grad_bf16,
            gate_proj_grad_bf16,
            down_proj_grad_bf16,
            prob_grad,
            None,
            None,
            None,
            None,
            *activation_gradients,
        )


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


def moe_swiglu(
    x: torch.Tensor,
    up_proj: torch.Tensor | FP8BlockwiseTensor,
    gate_proj: torch.Tensor | FP8BlockwiseTensor,
    down_proj: torch.Tensor | FP8BlockwiseTensor,
    probs: torch.Tensor,
    batch_sizes: torch.Tensor,
    moe_indices: torch.Tensor,
    aligned_batch_sizes: torch.Tensor | None = None,
    *,
    activation: type[SwiGLU] = SwiGLU,
    activation_parameters: tuple[torch.Tensor | None, ...] = (),
) -> torch.Tensor:
    """Run expert-parallel FP8 SwiGLU for routed MoE tokens.

    Computes MoE SwiGLU on routed inputs using grouped FP8 GEMMs and returns
    merged bf16 outputs in token order expected by the caller.

    Args:
        x: Routed token activations.
        up_proj: Expert up projections.
        gate_proj: Expert gate projections.
        down_proj: Expert down projections.
        probs: Per-token routing weights used in SwiGLU path.
        batch_sizes: Real token counts per expert.
        moe_indices: Grouped GEMM routing metadata for expert blocks.
        aligned_batch_sizes: Optional per-expert aligned sizes; if omitted, it is
            derived from ``batch_sizes`` using ``TMA_ALIGN``.
        activation: Forward/backward activation kernels and saved-state handling.
        activation_parameters: Optional trainable activation parameters.

    Returns:
        Output tensor in bf16.
    """
    if aligned_batch_sizes is None:
        aligned_batch_sizes = ((batch_sizes + TMA_ALIGN - 1) // TMA_ALIGN) * TMA_ALIGN

    up_proj = quant_maybe(up_proj, WEIGHT_QUANT_SIZE)
    gate_proj = quant_maybe(gate_proj, WEIGHT_QUANT_SIZE)
    down_proj = quant_maybe(down_proj, WEIGHT_QUANT_SIZE)

    return Fp8MoeSwiGLU.apply(  # type: ignore[no-any-return]
        x,
        up_proj,
        gate_proj,
        down_proj,
        probs,
        batch_sizes,
        aligned_batch_sizes,
        moe_indices,
        activation,
        *activation_parameters,
    )
