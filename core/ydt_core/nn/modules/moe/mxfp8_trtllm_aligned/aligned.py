"""MXFP8 routed experts for RL with FlashInfer TRTLLM rollouts."""

from typing import Any

import torch
from torch.autograd.function import once_differentiable

from ydt_core.device import is_blackwell
from ydt_core.fp8.tensor import FP8BlockwiseTensor
from ydt_core.logging.metrics.metric import ReduceOp
from ydt_core.nn.modules.moe.experts import ForwardImplBase, MoEMLP

from . import gemm, kernels
from .quantization import (
    ClipBounds,
    dequantize_weights,
    layout,
    pack_swiglu,
    quantize_weights,
    tokenize,
)


class _GroupedExperts(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        up: torch.Tensor,
        gate: torch.Tensor,
        down: torch.Tensor,
        offsets: torch.Tensor,
        indices: torch.Tensor,
        slots: torch.Tensor,
        bounds: ClipBounds,
        save: bool,
        collect_stats: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        rows, lengths = layout(indices.numel(), offsets)
        payload, scales, x_dq = tokenize(x.contiguous(), indices, rows, lengths, save)
        # YDT's up_proj is the activated branch (gate_proj in HF).
        projected = gemm.forward(
            payload, scales, *quantize_weights(up, gate), offsets, True
        )
        payload, scales, h_dq = pack_swiglu(
            projected, rows, lengths, bounds, save or collect_stats
        )
        output = gemm.forward(payload, scales, *quantize_weights(down), offsets, False)
        if save:
            # Keep parameter references so FSDP can reshard between forward and backward.
            ctx.save_for_backward(
                x_dq, projected, h_dq, up, gate, down, offsets, indices, slots
            )
            ctx.bounds = bounds
        ctx.set_materialize_grads(False)
        stats = None
        if collect_stats:
            assert h_dq is not None
            stats = torch.stack(
                [v.abs().amax() for v in (*projected.chunk(2, dim=-1), h_dq)]
            )
            ctx.mark_non_differentiable(stats)
        return output, stats

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any, grad: torch.Tensor, _stats: None
    ) -> tuple[torch.Tensor | None, ...]:
        x, projected, h, up, gate, down, offsets, indices, slots = ctx.saved_tensors
        grad = grad.contiguous()
        dh = gemm.dgrad(grad, dequantize_weights(down), offsets)
        d_down = gemm.wgrad(h, grad, offsets)
        dz = kernels.swiglu_grad(projected, dh, ctx.bounds)
        dx = gemm.dgrad(dz, dequantize_weights(up, gate), offsets)
        d_up, d_gate = dz.chunk(2, dim=-1)
        # Separate contiguous weight gradients avoid copying slices of a paired Wgrad.
        return (
            kernels.merge(dx, slots),
            gemm.wgrad(x, d_up, offsets, indices),
            gemm.wgrad(x, d_gate, offsets, indices),
            d_down,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class MXFP8TRTLLMAlignedMoEImpl(ForwardImplBase):
    """Native MXFP8 forward, BF16 straight-through backward on decoded operands."""

    def __init__(self, module: MoEMLP) -> None:
        cfg = module.config
        glu = cfg.glu
        if cfg.bias or glu.activation_fn != "SiLU" or glu.linear_offset != 0:
            raise ValueError(
                "MXFP8 TRTLLM expects bias-free SwiGLU with no linear offset"
            )
        if cfg.dim % 128 or cfg.hidden_dim % 128:
            raise ValueError(
                "MXFP8 TRTLLM requires model and expert dimensions divisible by 128"
            )
        self.bounds = (
            glu.activated_clip_min,
            glu.activated_clip_max,
            glu.linear_clip_min,
            glu.linear_clip_max,
        )

    def __call__(
        self,
        module: MoEMLP,
        x: torch.Tensor | FP8BlockwiseTensor,
        top_k_expert_scores: torch.Tensor,
        top_k_expert_indices: torch.Tensor | None,
        num_tokens_per_expert: torch.Tensor,
        up_proj: torch.Tensor,
        gate_proj: torch.Tensor,
        down_proj: torch.Tensor,
        token_drop_threshold: int | None = None,
    ) -> torch.Tensor:
        if (
            module.ep_degree != 1
            or token_drop_threshold is not None
            or top_k_expert_indices is None
        ):
            raise ValueError(
                "MXFP8 TRTLLM requires local routing without token dropping"
            )
        if not isinstance(x, torch.Tensor) or any(
            t.dtype != torch.bfloat16 for t in (x, up_proj, gate_proj, down_proj)
        ):
            raise ValueError(
                "MXFP8 TRTLLM requires BF16 activations and expert weights"
            )
        if not x.is_cuda or not is_blackwell():
            raise ValueError("Native MXFP8 requires a Blackwell GPU")
        if not x.shape[0]:
            if module.activation_stats_enabled:
                for name in ("up", "gate", "gated_up", "down", "unpermute_out"):
                    module.save_activation_stat(name, x.new_zeros(()), ReduceOp.ABSMAX)
            # Preserve zero gradients for the router and all expert parameters.
            return x + (
                top_k_expert_scores.sum()
                + sum(w.flatten()[:0].sum() for w in (up_proj, gate_proj, down_proj))
            ).to(x.dtype)

        # indices maps expert rows to input tokens. slots restores original top-k order.
        order = torch.argsort(top_k_expert_indices.flatten(), stable=True)
        indices = (order // top_k_expert_indices.shape[1]).int()
        slots = (
            torch.empty_like(order)
            .scatter_(0, order, torch.arange(order.numel(), device=order.device))
            .reshape_as(top_k_expert_indices)
        )
        offsets = torch.nn.functional.pad(
            num_tokens_per_expert.cumsum(0, dtype=torch.int32), (1, 0)
        )
        save = torch.is_grad_enabled() and any(
            t.requires_grad for t in (x, up_proj, gate_proj, down_proj)
        )
        output, stats = _GroupedExperts.apply(  # type: ignore[no-untyped-call]
            x,
            up_proj,
            gate_proj,
            down_proj,
            offsets,
            indices,
            slots,
            self.bounds,
            save,
            module.activation_stats_enabled,
        )
        merged: torch.Tensor = kernels.WeightedSum.apply(  # type: ignore[no-untyped-call]
            output, slots, top_k_expert_scores.contiguous()
        )
        if stats is not None:
            for name, maximum in zip(
                ("up", "gate", "gated_up"), stats.unbind(), strict=True
            ):
                module.save_activation_stat(name, maximum, ReduceOp.ABSMAX)
            module.save_activation_stat("down", output, ReduceOp.ABSMAX)
            module.save_activation_stat("unpermute_out", merged, ReduceOp.ABSMAX)
        return merged
