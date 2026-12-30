"""QuACK grouped GEMMs with variable-length expert segments."""

import torch
from quack.blockscaled import (  # type: ignore[import-untyped]
    MXFP8_E4M3,
    BlockScaledOperand,
)
from quack.gemm_interface import gemm  # type: ignore[import-untyped]


@torch.library.custom_op("ydt_mxfp8_trtllm::forward", mutates_args=())
def forward(
    x: torch.Tensor,
    scales: torch.Tensor,
    weights: torch.Tensor,
    weight_scales: torch.Tensor,
    offsets: torch.Tensor,
    fp32: bool,
) -> torch.Tensor:
    result: torch.Tensor = gemm(
        BlockScaledOperand.from_parts(x, scales, MXFP8_E4M3),
        BlockScaledOperand.from_parts(weights, weight_scales, MXFP8_E4M3).mT,
        cu_seqlens_m=offsets,
        out_dtype=torch.float32 if fp32 else torch.bfloat16,
        tuned=False,
    )
    return result


@forward.register_fake
def _forward_fake(
    x: torch.Tensor,
    scales: torch.Tensor,
    weights: torch.Tensor,
    weight_scales: torch.Tensor,
    offsets: torch.Tensor,
    fp32: bool,
) -> torch.Tensor:
    return x.new_empty(
        (x.shape[0], weights.shape[1]), dtype=torch.float32 if fp32 else torch.bfloat16
    )


@torch.library.custom_op("ydt_mxfp8_trtllm::dgrad", mutates_args=())
def dgrad(
    grad: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    result: torch.Tensor = gemm(
        grad, weights.mT, cu_seqlens_m=offsets, out_dtype=torch.bfloat16, tuned=False
    )
    return result


@dgrad.register_fake
def _dgrad_fake(
    grad: torch.Tensor, weights: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    return grad.new_empty((grad.shape[0], weights.shape[1]))


@torch.library.custom_op("ydt_mxfp8_trtllm::wgrad", mutates_args=())
def wgrad(
    x: torch.Tensor,
    grad: torch.Tensor,
    offsets: torch.Tensor,
    indices: torch.Tensor | None = None,
) -> torch.Tensor:
    result: torch.Tensor = gemm(
        x.T,
        grad,
        cu_seqlens_k=offsets,
        A_idx=indices,
        out_dtype=torch.bfloat16,
        tuned=False,
    )
    return result


@wgrad.register_fake
def _wgrad_fake(
    x: torch.Tensor,
    grad: torch.Tensor,
    offsets: torch.Tensor,
    indices: torch.Tensor | None = None,
) -> torch.Tensor:
    return x.new_empty((offsets.shape[0] - 1, x.shape[1], grad.shape[1]))
