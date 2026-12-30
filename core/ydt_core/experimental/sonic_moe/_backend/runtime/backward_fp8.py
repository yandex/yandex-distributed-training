# Copyright (c) 2025, Wentao Guo, Mayank Mishra, Xinle Cheng, Ion Stoica, Tri Dao
# Modified by YANDEX LLC.
# ruff: noqa
# mypy: ignore-errors
# fmt: off

"""Backward pass for MXFP8 blockscaled MoE (SM90).

Split precision, mirroring the forward path:
  - Gradients w.r.t. activations (dx from the up-projection, da/dh from the
    down-projection) are computed with MXFP8 blockscaled grouped GEMMs, same
    kernels as the forward. The activation-grad GEMMs contract over the forward
    GEMM's N axis, so they need the weight in the transposed layout. Backward
    transposes the saved FP8 payload and its block scales.
    The down-projection's `dout @ w2`
    GEMM fuses the SwiGLU/GeGLU backward into its epilogue (`GemmDGatedSm90`
    composed with the blockscaled SM90 mainloop — see
    `ydt_core.experimental.sonic_moe._backend.kernels.gemm_blockscaled.mxfp8_gemm_dgated_sm90`), same as the bf16
    path's fused `gemm_dgated`; the up-projection's `dh @ w1` has no
    activation to fuse, so it's a plain blockscaled GEMM.
  - Gradients w.r.t. weights (dw1, dw2) are computed with the bf16 grouped GEMM
    (`ydt_core.experimental.sonic_moe._backend.kernels.gemm.gemm`), same as the bf16 ydt_sonicmoe backward path.
"""

import torch
from ..kernels.gemm_blockscaled import (
    mxfp8_gemm_act_sm90,
    mxfp8_gemm_dgated_sm90,
    mxfp8_gemm_gated_tuned_sm90,
    quantize_act,
    quantize_weight_sm90,
)
from ..kernels.config import GemmConfig
from ..kernels.gemm import gemm
from .enums import ActivationType
from .backward import _token_broadcast_backward
from ..kernels.forward import _router_forward
from .fp8_tensor import FP8BlockwiseTensor, transpose_weight_qsc
from ..kernels.triton_kernels import gather_padded_sfa

_GATHER_CONFIG = GemmConfig(
    tile_m=128,
    tile_n=256,
    cluster_m=2,
    cluster_n=1,
    pingpong=False,
    is_dynamic_persistent=False,
)


def _weight_fwd_qsc(
    w: torch.Tensor | FP8BlockwiseTensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward-layout blockwise-FP8 (qdata, scale) for a weight: reuse a pre-quantized
    `FP8BlockwiseTensor`'s stored 128x128 payload, or quantize a bf16 weight."""
    if isinstance(w, FP8BlockwiseTensor):
        assert w._quant_block_size == (128, 128), "weight must be a 128x128 quant"
        return (w._data, w._scale)
    return quantize_weight_sm90(w)


def _weight_grad_dtype(w: torch.Tensor | FP8BlockwiseTensor) -> torch.dtype:
    """Autograd-visible dtype for a weight's (dense) gradient — the bf16 weight's own
    dtype, or an `FP8BlockwiseTensor`'s `_grad_dtype`."""
    return w._grad_dtype if isinstance(w, FP8BlockwiseTensor) else w.dtype


class _UpProjectionFP8(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w1: torch.Tensor,
        expert_frequency_offset: torch.Tensor,
        x_gather_idx: torch.Tensor,
        s_reverse_scatter_idx: torch.Tensor,
        padded_gather_idx: torch.Tensor,
        padded_grouped_idx: torch.Tensor,
        total_padded_M: int,
        T: int,
        TK: int,
        K: int | None,
        num_activated_expert_per_token_offset: torch.Tensor | None,
        activation_type: ActivationType,
        is_inference_mode: bool,
        x_fp8: FP8BlockwiseTensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        E, N1, H = w1.shape
        intermediate_size = N1 // 2
        device = x.device
        if x_fp8 is not None:
            x_q, x_sc = (x_fp8._data, x_fp8._scale)
        else:
            x_q, x_sc = quantize_act(x)
        w1_q, w1_sc = _weight_fwd_qsc(w1)
        sfa_up = gather_padded_sfa(x_sc, padded_gather_idx, total_padded_M)
        B1, B1_sc = (w1_q.mT, w1_sc.mT)
        h = torch.empty(TK, 2 * intermediate_size, dtype=x.dtype, device=device) if not is_inference_mode else None
        a = torch.empty(TK, intermediate_size, dtype=x.dtype, device=device)
        mxfp8_gemm_gated_tuned_sm90.fn(
            x_q,
            B1,
            sfa_up,
            B1_sc,
            h,
            a,
            None,
            None,
            activation_type.value,
            expert_frequency_offset,
            x_gather_idx,
            False,
            config=_GATHER_CONFIG,
        )
        ctx.T = T
        ctx.K = K
        ctx.E = E
        ctx.H = H
        ctx.total_padded_M = total_padded_M
        ctx.w1_grad_dtype = _weight_grad_dtype(w1)
        ctx.save_for_backward(
            x,
            w1_q,
            w1_sc,
            expert_frequency_offset,
            x_gather_idx,
            s_reverse_scatter_idx,
            padded_grouped_idx,
            num_activated_expert_per_token_offset,
        )
        ctx.mark_non_differentiable(a)
        ctx.set_materialize_grads(False)
        return (a, h)

    @staticmethod
    def backward(ctx, _: None, dh: torch.Tensor):
        (
            x,
            w1_q,
            w1_sc,
            expert_frequency_offset,
            x_gather_idx,
            s_reverse_scatter_idx,
            padded_grouped_idx,
            num_activated_expert_per_token_offset,
        ) = ctx.saved_tensors
        T, K, E, H = (ctx.T, ctx.K, ctx.E, ctx.H)
        total_padded_M = ctx.total_padded_M
        device = dh.device
        dh = dh.contiguous()
        dh_q, dh_sc = quantize_act(dh)
        sfa_dx = gather_padded_sfa(dh_sc, padded_grouped_idx, total_padded_M)
        w1_bwd_q, w1_bwd_sc = transpose_weight_qsc(w1_q, w1_sc)
        B1_bwd, B1_bwd_sc = (w1_bwd_q.mT, w1_bwd_sc.mT)
        _, dx_expanded = mxfp8_gemm_act_sm90(
            dh_q,
            B1_bwd,
            sfa_dx,
            B1_bwd_sc,
            activation=None,
            out_dtype=dh.dtype,
            postact_dtype=dh.dtype,
            cu_seqlens_m=expert_frequency_offset,
            store_preact=False,
            tuned=False,
        )
        del dh_q, dh_sc, sfa_dx
        del B1_bwd, B1_bwd_sc, w1_bwd_q, w1_bwd_sc
        dx_reduced = torch.empty(T, H, dtype=dh.dtype, device=device)
        _token_broadcast_backward(
            dx_reduced=dx_reduced,
            dx_expanded=dx_expanded,
            s_reverse_scatter_idx=s_reverse_scatter_idx,
            num_activated_expert_per_token_offset=num_activated_expert_per_token_offset,
            varlen_K_max=E if K is None else K,
            H=H,
            is_varlen_K=K is None,
        )
        del dx_expanded
        dw1 = torch.empty(w1_q.shape, dtype=ctx.w1_grad_dtype, device=device)
        gemm(
            x.T,
            dh,
            out=dw1.mT,
            cu_seqlens_k=expert_frequency_offset,
            A_idx=x_gather_idx,
            batch_idx_permute=None,
            dynamic_scheduler=False,
        )
        return (dx_reduced, dw1, *[None] * 13)


class _DownProjectionFP8(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        a: torch.Tensor | FP8BlockwiseTensor,
        h: torch.Tensor,
        w2: torch.Tensor,
        topk_scores: torch.Tensor,
        expert_frequency_offset: torch.Tensor,
        x_gather_idx: torch.Tensor,
        s_scatter_idx: torch.Tensor,
        s_reverse_scatter_idx: torch.Tensor,
        padded_gather_idx: torch.Tensor,
        padded_grouped_idx: torch.Tensor,
        total_padded_M: int,
        T: int,
        K: int | None,
        num_activated_expert_per_token_offset: torch.Tensor | None,
        activation_type: ActivationType,
    ) -> torch.Tensor:
        E, H, _intermediate_size = w2.shape
        device = a.device
        w2_q, w2_sc = _weight_fwd_qsc(w2)
        B2, B2_sc = (w2_q.mT, w2_sc.mT)
        if isinstance(a, FP8BlockwiseTensor):
            assert a._quant_block_size == (1, 128)
            a_q, a_sc = (a._data, a._scale)
        else:
            a_q, a_sc = quantize_act(a)
        sfa_down = gather_padded_sfa(a_sc, padded_grouped_idx, total_padded_M)
        _, y = mxfp8_gemm_act_sm90(
            a_q,
            B2,
            sfa_down,
            B2_sc,
            activation=None,
            out_dtype=a.dtype,
            postact_dtype=a.dtype,
            cu_seqlens_m=expert_frequency_offset,
            store_preact=False,
            tuned=False,
        )
        del a_q, a_sc, sfa_down, B2, B2_sc
        o = torch.empty(T, H, device=device, dtype=a.dtype)
        topk_scores_flat = topk_scores.reshape(-1)
        _router_forward(
            y=y,
            o=o,
            topk_scores=topk_scores_flat,
            s_reverse_scatter_idx=s_reverse_scatter_idx,
            num_activated_expert_per_token_offset=num_activated_expert_per_token_offset,
            varlen_K_max=E if K is None else K,
            H=H,
            is_varlen_K=K is None,
        )
        ctx.save_for_backward(
            h,
            w2_q,
            w2_sc,
            topk_scores_flat,
            expert_frequency_offset,
            x_gather_idx,
            s_scatter_idx,
            padded_gather_idx,
        )
        ctx.T = T
        ctx.K = K
        ctx.total_padded_M = total_padded_M
        ctx.activation_type = activation_type
        ctx.w2_grad_dtype = _weight_grad_dtype(w2)
        return o

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        (
            h,
            w2_q,
            w2_sc,
            topk_scores,
            expert_frequency_offset,
            x_gather_idx,
            s_scatter_idx,
            padded_gather_idx,
        ) = ctx.saved_tensors
        T, K = (ctx.T, ctx.K)
        total_padded_M = ctx.total_padded_M
        activation_type = ctx.activation_type
        device = dout.device
        dout = dout.contiguous()
        s = topk_scores[s_scatter_idx.long()]
        dout_q, dout_sc = quantize_act(dout)
        sfa_da = gather_padded_sfa(dout_sc, padded_gather_idx, total_padded_M)
        w2_bwd_q, w2_bwd_sc = transpose_weight_qsc(w2_q, w2_sc)
        B2_bwd, B2_bwd_sc = (w2_bwd_q.mT, w2_bwd_sc.mT)
        dh, a_prime, ds_partial = mxfp8_gemm_dgated_sm90(
            dout_q,
            B2_bwd,
            sfa_da,
            B2_bwd_sc,
            h,
            colvec_scale=s,
            activation=activation_type.value,
            colvec_reduce=True,
            cu_seqlens_m=expert_frequency_offset,
            A_idx=x_gather_idx,
            config=_GATHER_CONFIG,
        )
        del dout_q, dout_sc, sfa_da, s
        del B2_bwd, B2_bwd_sc, w2_bwd_q, w2_bwd_sc
        dw2 = torch.empty(w2_q.shape, dtype=ctx.w2_grad_dtype, device=device)
        gemm(
            dout.T,
            a_prime,
            out=dw2,
            cu_seqlens_k=expert_frequency_offset,
            A_idx=x_gather_idx,
            batch_idx_permute=None,
            dynamic_scheduler=False,
        )
        del a_prime
        ds = torch.empty_like(topk_scores)
        ds[s_scatter_idx.long()] = ds_partial.to(ds.dtype)
        if K is not None:
            ds = ds.view(T, K)
        return (None, dh, dw2, ds, *[None] * 11)
