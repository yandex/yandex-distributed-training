"""Fused RMSNorm gate returning FP32 updates for standard residual addition."""
# ruff: noqa: PLC0415, PLR2004

from __future__ import annotations

from typing import Any, cast

import torch


@torch.library.custom_op("ydt::engram_gate_fwd", mutates_args=())
def _gate_fwd(
    x: torch.Tensor,
    kv: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    key_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from .engram_gate_fwd_cuda import get_engram_gate_fwd_kernel_cuda

    tokens, streams, hidden = x.shape
    output = torch.empty_like(x)
    stats = [
        torch.empty((tokens, streams), dtype=torch.float32, device=x.device)
        for _ in range(4)
    ]
    if tokens:
        with torch.cuda.device(x.device):
            blocks = torch.cuda.get_device_properties(x.device).multi_processor_count
            kernel = get_engram_gate_fwd_kernel_cuda(
                hidden,
                eps,
                hidden**-0.5,
                blocks,
                1e-6,
                streams,
                True,
                False,
                False,
                key_eps=key_eps,
            )
            kernel(x, kv, weight, None, output, *stats)
    return output, stats[0], stats[1], stats[2], stats[3]


@_gate_fwd.register_fake
def _gate_fwd_fake(
    x: torch.Tensor,
    kv: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    key_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    stats = [
        torch.empty(x.shape[:2], dtype=torch.float32, device=x.device) for _ in range(4)
    ]
    return torch.empty_like(x), stats[0], stats[1], stats[2], stats[3]


@torch.library.custom_op("ydt::engram_gate_bwd", mutates_args=())
def _gate_bwd(
    grad: torch.Tensor,
    x: torch.Tensor,
    kv: torch.Tensor,
    weight: torch.Tensor,
    dot: torch.Tensor,
    gate: torch.Tensor,
    rstd_x: torch.Tensor,
    rstd_k: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from .engram_gate_bwd_cuda import get_engram_gate_bwd_kernel_cuda

    dx, dkv = torch.empty_like(x), torch.empty_like(kv)
    if not x.shape[0]:
        return dx, dkv, torch.zeros_like(weight)
    with torch.cuda.device(x.device):
        blocks = torch.cuda.get_device_properties(x.device).multi_processor_count
        hidden = x.shape[-1]
        partial = weight.new_empty(blocks, *weight.shape)
        kernel = get_engram_gate_bwd_kernel_cuda(
            hidden,
            hidden**-0.5,
            blocks,
            1e-6,
            x.shape[1],
            has_image_token_mask=False,
        )
        kernel(grad, x, kv, weight, dot, gate, rstd_x, rstd_k, None, dx, dkv, partial)
    return dx, dkv, partial.sum(0)


@_gate_bwd.register_fake
def _gate_bwd_fake(
    grad: torch.Tensor,
    x: torch.Tensor,
    kv: torch.Tensor,
    weight: torch.Tensor,
    dot: torch.Tensor,
    gate: torch.Tensor,
    rstd_x: torch.Tensor,
    rstd_k: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(kv), torch.empty_like(weight)


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        kv: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        key_eps: float,
    ) -> torch.Tensor:
        x, kv, weight = x.contiguous(), kv.contiguous(), weight.contiguous()
        output, dot, gate, rx, rk = _gate_fwd(x, kv, weight, eps, key_eps)
        ctx.save_for_backward(x, kv, weight, dot, gate, rx, rk)
        return cast("torch.Tensor", output)

    @staticmethod
    def backward(
        ctx: Any, grad: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None]:
        x, kv, weight, dot, gate, rx, rk = ctx.saved_tensors
        dx, dkv, dw = _gate_bwd(grad.contiguous(), x, kv, weight, dot, gate, rx, rk)
        return dx, dkv, dw, None, None


def gate_update(
    x: torch.Tensor,
    kv: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    eps: float,
    key_eps: float,
) -> torch.Tensor:
    if not x.is_cuda or x.dtype != torch.float32 or kv.dtype != torch.bfloat16:
        raise ValueError(
            "TileLang Engram gate requires CUDA FP32 hidden states and BF16 projected KV"
        )
    if (
        x.ndim != 3
        or x.shape[1] not in (1, 2, 4, 8)
        or x.shape[2] < 512
        or x.shape[2] % 256
        or kv.shape != (x.shape[0], x.shape[1] + 1, x.shape[2])
        or kv.device != x.device
    ):
        raise ValueError(
            "TileLang Engram gate requires 1, 2, 4 or 8 streams and hidden size >= 512 divisible by 256"
        )
    # FP32 product preserves FP32 norm parameters and leaves gradients in autograd.
    # GroupedRMSNorm stores single-stream weights as [hidden].
    weight = (query_weight.float() * key_weight.float()).reshape(x.shape[1:])
    return cast("torch.Tensor", _Gate.apply(x, kv, weight, eps, key_eps))  # type: ignore[no-untyped-call]
