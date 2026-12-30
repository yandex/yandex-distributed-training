# Copyright (c) 2025-2026, QuACK team.
# Modified by YANDEX LLC.
# ruff: noqa
# mypy: ignore-errors
# fmt: off

"""SM90 Sonic grouped BF16 weight-gradient launch and FP8 epilogue helpers."""

from typing import Optional, Literal
from functools import partial
import torch
import torch.nn.functional as F
from torch import Tensor
from ..primitives.gemm_config import GemmConfig, _get_sm90_configs
from ..primitives.rounding import RoundingMode
from ..primitives.dsl import get_device_capacity
from .autotuner import autotune, AutotuneConfig
from .gemm_dispatch import gemm as gemm_dispatch

ActActivation = Literal[None, "silu", "silu-tanh", "relu", "relu_sq", "gelu_tanh_approx", "tanh"]


GatedActivation = Literal[
    "swiglu",
    "swiglu-tanh",
    "swiglu_oai",
    "swiglu_oai-tanh",
    "reglu",
    "geglu",
    "glu",
]


Activation = Literal[
    None,
    "silu",
    "silu-tanh",
    "relu",
    "relu_sq",
    "gelu_tanh_approx",
    "tanh",
    "swiglu",
    "swiglu-tanh",
    "swiglu_oai",
    "swiglu_oai-tanh",
    "reglu",
    "geglu",
    "glu",
]


def _empty_k_matmul_into(
    out: Tensor,
    *,
    bias: Optional[Tensor] = None,
    C: Optional[Tensor] = None,
    beta: float | Tensor = 1.0,
) -> None:
    """K=0 fast path: write `beta * C + bias` (or zero if neither) into `out`.

    Used by every gemm-flavored wrapper to skip a kernel launch when the
    contraction dim is empty. The matmul A @ B contributes zero, so the only
    remaining terms are the C term and the (broadcast) bias.
    """
    if C is not None:
        if isinstance(beta, float) and beta == 1.0:
            out.copy_(C)
        else:
            torch.mul(C, beta, out=out)
    else:
        out.zero_()
    if bias is not None:
        out += bias


def _silu_tanh(x: Tensor) -> Tensor:
    x_half = 0.5 * x
    return x_half * torch.tanh(x_half) + x_half


def _swiglu_oai_tanh(gate: Tensor, up: Tensor, alpha: float = 1.702) -> Tensor:
    gate_half = 0.5 * gate
    return (gate_half * torch.tanh(alpha * gate_half) + gate_half) * (up + 1)


def _concat_interleave_bias(t):
    """Interleave [gate; up] along last dim for bias vectors."""
    half = t.shape[-1] // 2
    return t.unflatten(-1, (2, half)).transpose(-2, -1).flatten(-2, -1)


def prune_invalid_gemm_configs(configs, named_args: dict, **kwargs):
    kwargs = named_args | kwargs
    device_capacity = get_device_capacity(kwargs["A"].device)[0]
    configs = [conf for conf in configs if conf.kwargs["config"].device_capacity == device_capacity]
    gather_A = kwargs.get("A_idx", None) is not None
    varlen_m = kwargs.get("cu_seqlens_m", None) is not None
    if varlen_m or gather_A:  # Doesn't support swap_ab
        configs = [conf for conf in configs if not conf.kwargs["config"].swap_ab]
    if gather_A:
        configs = [conf for conf in configs if conf.kwargs["config"].cluster_n == 1]
        if device_capacity == 9:
            configs = [conf for conf in configs if conf.kwargs["config"].tile_n != 208]
            configs = [conf for conf in configs if not conf.kwargs["config"].is_dynamic_persistent]
    # use_tma_gather only valid when gather_A is active on SM100/SM110
    if not gather_A or device_capacity not in [10, 11]:
        configs = [conf for conf in configs if not conf.kwargs["config"].use_tma_gather]
    if kwargs.get("SFA", None) is not None:  # blockscaled (SM100 tcgen05 MMA constraints)

        def _blockscaled_ok(c: GemmConfig) -> bool:
            return (
                c.device_capacity in (10, 11)
                and not c.swap_ab  # untested with blockscaled; SFA/SFB would swap too
                and c.tile_k is None  # tile_k is derived from the MMA instruction
                and c.tile_m in (128, 256)
                # SF tmem datapath is 64-N granular; tcgen05 MMA N is capped at 256
                and c.tile_n % 64 == 0
                and 64 <= c.tile_n <= 256
                # SF multicast is limited to 4 CTAs per cluster dim
                and c.cluster_m <= 4
                and c.cluster_n <= 4
            )

        configs = [conf for conf in configs if _blockscaled_ok(conf.kwargs["config"])]
    return configs


@autotune(
    configs=[AutotuneConfig(config=c) for c in _get_sm90_configs()],
    key=["dynamic_scheduler"],
    prune_configs_by={"early_config_prune": prune_invalid_gemm_configs},
)
def gemm_tuned(
    # (M, K) or (L, M, K) or (total_M, K) if varlen_m or (M, total_K) if varlen_k or (whatever, K) if gather_A with varlen_m or (M, whatever) if gather_A with varlen_k
    A: Tensor,
    B: Tensor,  # (K, N) or (L, K, N) or (total_K, N) if varlen_k
    out: Tensor,  # (M, N) or (L, M, N) or (total_M, N) if varlen_m
    C: Optional[Tensor] = None,  # (M, N) or (L, M, N) or (total_M, N) if varlen_m
    bias: Optional[Tensor] = None,  # (N,) or (L, N)
    alpha: float | Tensor = 1.0,  # (1,)
    beta: float | Tensor = 1.0,  # (1,)
    cu_seqlens_m: Optional[Tensor] = None,  # (L+1), int32
    cu_seqlens_k: Optional[Tensor] = None,  # (L+1), int32
    A_idx: Optional[Tensor] = None,  # (total_M,) or (total_K,) indices for gather_A when varlen
    batch_idx_permute: Optional[Tensor] = None,  # (L,) permutation of batch indices for scheduler
    add_to_output: bool = False,
    dynamic_scheduler: bool = False,
    config: Optional[GemmConfig] = None,
    rounding_mode: int = RoundingMode.RN,
    sr_seed: int | Tensor = 0,
    concat_layout: tuple | None = None,  # tensors whose non-contiguous dim is concat [gate; up]
    SFA: Optional[Tensor] = None,  # (L, rm, rk, 32, 4, 4) blocked scale factors
    SFB: Optional[Tensor] = None,  # (L, rn, rk, 32, 4, 4)
) -> None:
    if cu_seqlens_k is None or cu_seqlens_m is not None or SFA is not None or SFB is not None:
        raise ValueError("Sonic gradW requires grouped BF16 varlen-K inputs")
    if get_device_capacity(A.device)[0] != 9:
        raise ValueError("Sonic gradW requires SM90")
    if config is None:
        config = GemmConfig(
            tile_m=128,
            tile_n=192,
            cluster_m=2,
            cluster_n=1,
            pingpong=True,
            is_dynamic_persistent=False,
        )
    varlen_m = cu_seqlens_m is not None
    varlen_k = cu_seqlens_k is not None
    varlen = varlen_m or varlen_k
    gather_A = A_idx is not None
    if gather_A:
        assert varlen, "gather_A requires either varlen_m or varlen_k"
        assert config.cluster_n == 1, "gather_A requires cluster_n=1"
    if varlen_m:
        assert not config.swap_ab, "Variable-length sequences not supported with swap_ab"
    if A.ndim == 2 and not varlen:
        A = A.unsqueeze(0)  # (1, M, K)
    B = B.mT  # (N, K) or (L, N, K) or (N, total_K)
    if B.ndim == 2 and not varlen_k:
        B = B.unsqueeze(0)  # (1, N, K)
    if C is not None and C.ndim == 2 and not varlen_m:
        C = C.unsqueeze(0)  # (1, M, N)
    if out.ndim == 2 and not varlen_m:
        out = out.unsqueeze(0)
    if bias is not None and bias.ndim == 1:
        bias = bias.unsqueeze(0)  # (L, N)
    batch_size = B.shape[0] if not varlen_k else cu_seqlens_k.shape[0] - 1
    if varlen_m:
        # If gather_A (A_idx provided), use its length; otherwise use A.shape[0]
        total_m = A_idx.shape[0] if A_idx is not None else A.shape[0]
        out_shape = (total_m, B.shape[-2])
    else:
        out_shape = (batch_size, A.shape[-2], B.shape[-2])
    assert out.shape == out_shape, f"out shape mismatch: {out.shape} vs {out_shape}"
    dynamic_scheduler = dynamic_scheduler or config.is_dynamic_persistent
    tile_count_semaphore = (
        torch.zeros(1, dtype=torch.int32, device=A.device)
        if dynamic_scheduler and get_device_capacity(A.device)[0] == 9
        else None
    )
    # Handle bias concat layout: transform "bias" key to kernel-level key or permute data.
    if concat_layout and "bias" in concat_layout:
        if bias is not None and bias.dtype.itemsize >= 4:
            # fp32: kernel permutes via layout; replace "bias" with the kernel-level key
            concat_layout = tuple("mRowVecBroadcast" if k == "bias" else k for k in concat_layout)
        else:
            # No bias or sub-fp32: strip "bias" from concat_layout; permute data if needed
            concat_layout = tuple(k for k in concat_layout if k != "bias")
            if bias is not None:
                bias = _concat_interleave_bias(bias)
    # When swap_ab, A↔B (out/C stay, but .mT flips their strides so the kernel
    # auto-detects the correct non-contiguous dim).
    _swap_map = {
        "A": "B",
        "B": "A",
        "out": "out",
        "C": "C",
        "mRowVecBroadcast": "mColVecBroadcast",
    }
    swapped_concat = (
        tuple(_swap_map.get(k, k) for k in concat_layout) if config.swap_ab and concat_layout else concat_layout
    )
    gemm_dispatch(
        A if not config.swap_ab else B,
        B if not config.swap_ab else A,
        out if not config.swap_ab else out.mT,
        (C if not config.swap_ab else C.mT) if C is not None else None,
        tile_count_semaphore,
        config.tile_m,
        config.tile_n,
        config.cluster_m,
        config.cluster_n,
        config.cluster_k,
        pingpong=config.pingpong,
        persistent=True,
        is_dynamic_persistent=dynamic_scheduler,
        max_swizzle_size=config.max_swizzle_size,
        rowvec_bias=bias if not config.swap_ab else None,
        colvec_bias=bias if config.swap_ab else None,
        alpha=alpha,
        beta=beta,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        batch_idx_permute=batch_idx_permute,
        add_to_output=add_to_output,
        rounding_mode=rounding_mode,
        sr_seed=sr_seed,
        use_tma_gather=config.use_tma_gather,
        concat_layout=swapped_concat,
        num_warps=config.num_warps,
        tile_K=config.tile_k,
        SFA=SFA,
        SFB=SFB,
    )


def gemm(
    A: Tensor,
    B: Tensor,
    *,
    out: Tensor,
    cu_seqlens_k: Tensor,
    A_idx: Optional[Tensor] = None,
    batch_idx_permute: Optional[Tensor] = None,
    dynamic_scheduler: bool = False,
    tuned: bool = True,
) -> Tensor:
    """Compute Sonic's grouped BF16 gradW, retaining default autotuning."""
    if A.dtype != torch.bfloat16 or B.dtype != torch.bfloat16 or out.dtype != torch.bfloat16:
        raise ValueError("Sonic gradW requires BF16 input and output tensors")
    if out.numel() == 0:
        return out
    if A.numel() == 0:
        out.zero_()
        return out
    _gradw_out(A, B, out, cu_seqlens_k, A_idx, batch_idx_permute, dynamic_scheduler, tuned)
    return out


@torch.library.custom_op("ydt_sonic::gradw_out", mutates_args=("out",), device_types="cuda")
def _gradw_out(
    A: Tensor,
    B: Tensor,
    out: Tensor,
    cu_seqlens_k: Tensor,
    A_idx: Optional[Tensor] = None,
    batch_idx_permute: Optional[Tensor] = None,
    dynamic_scheduler: bool = False,
    tuned: bool = True,
) -> None:
    fn = gemm_tuned if tuned else partial(gemm_tuned.fn, config=None)
    fn(
        A,
        B,
        out,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        batch_idx_permute=batch_idx_permute,
        dynamic_scheduler=dynamic_scheduler,
    )


@_gradw_out.register_fake
def _gradw_out_fake(
    A,
    B,
    out,
    cu_seqlens_k,
    A_idx=None,
    batch_idx_permute=None,
    dynamic_scheduler=False,
    tuned=True,
):
    return None


gated_to_pytorch_fn_map = {
    "swiglu": lambda gate, up: F.silu(gate) * up,
    "swiglu-tanh": lambda gate, up: _silu_tanh(gate) * up,
    "swiglu_oai": lambda gate, up: gate * torch.sigmoid(1.702 * gate) * (up + 1),
    "swiglu_oai-tanh": _swiglu_oai_tanh,
    "reglu": lambda gate, up: F.relu(gate) * up,
    "geglu": lambda gate, up: F.gelu(gate, approximate="tanh") * up,
    "glu": lambda gate, up: torch.sigmoid(gate) * up,
}
