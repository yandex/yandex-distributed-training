# flake8: noqa: F722
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, cast

import torch
from beartype import beartype
from fla.ops.cp.context import build_cp_context
from fla.ops.gdn2 import chunk_gdn2, fused_recurrent_gdn2
from jaxtyping import Float, jaxtyped
from torch import Tensor
from torch.distributed.device_mesh import DeviceMesh

from ydt_core.data.batch import SequenceData
from ydt_core.nn.modules.attention._base import AttentionStateCache
from ydt_core.nn.modules.attention.delta_rule import (
    apply_conv,
    reshape_heads,
    update_state_cache,
)

if TYPE_CHECKING:
    from ydt_core.nn.modules.attention.gdn2 import (
        GatedDeltaNet2,
        GatedDeltaNet2ConfigBase,
    )


# Match FLA GDN-2: prefer the recurrent kernel for short inference sequences.
_FUSED_RECURRENT_MAX_LEN = 64


class GatedDeltaRule2Base(ABC):
    def __init__(
        self,
        config: "GatedDeltaNet2ConfigBase[GatedDeltaNet2]",
        cp_mesh: DeviceMesh | None = None,
    ) -> None:
        self.config = config
        self.num_local_k_heads = self.config.num_k_heads
        self.num_local_v_heads = self.config.num_v_heads
        self.cp_mesh = cp_mesh
        self.allow_neg_eigval = config.allow_neg_eigval
        self.safe_gate = config.safe_gate
        self.lower_bound = config.lower_bound

    @abstractmethod
    def __call__(
        self,
        xq: Float[Tensor, "t {self.config.head_k_dim}*{self.num_local_k_heads}"],
        xk: Float[Tensor, "t {self.config.head_k_dim}*{self.num_local_k_heads}"],
        xv: Float[Tensor, "t {self.config.head_v_dim}*{self.num_local_v_heads}"],
        sequence_data: SequenceData,
        q_conv1d_weight: Float[
            Tensor,
            "{self.config.head_k_dim}*{self.num_local_k_heads} 1 {self.config.conv_kernel_size}",
        ],
        k_conv1d_weight: Float[
            Tensor,
            "{self.config.head_k_dim}*{self.num_local_k_heads} 1 {self.config.conv_kernel_size}",
        ],
        v_conv1d_weight: Float[
            Tensor,
            "{self.config.head_v_dim}*{self.num_local_v_heads} 1 {self.config.conv_kernel_size}",
        ],
        xb: Float[Tensor, "t {self.config.head_k_dim}*{self.num_local_k_heads}"],
        xw: Float[Tensor, "t {self.config.head_v_dim}*{self.num_local_v_heads}"],
        alpha: Float[Tensor, "t {self.config.head_k_dim}*{self.num_local_k_heads}"],
        a_log_bias: Float[Tensor, " {self.num_local_k_heads}"],
        dt_bias: Float[Tensor, " {self.config.head_k_dim}*{self.num_local_k_heads}"],
        state_cache: AttentionStateCache | None = None,
        training: bool = True,
    ) -> Float[Tensor, "t {self.num_local_v_heads} {self.config.head_v_dim}"]: ...


class FLAGatedDeltaRule2(GatedDeltaRule2Base):
    @jaxtyped(typechecker=beartype)
    def __call__(
        self,
        xq: Float[Tensor, "t {self.config.head_k_dim}*{self.num_local_k_heads}"],
        xk: Float[Tensor, "t {self.config.head_k_dim}*{self.num_local_k_heads}"],
        xv: Float[Tensor, "t {self.config.head_v_dim}*{self.num_local_v_heads}"],
        sequence_data: SequenceData,
        q_conv1d_weight: Float[
            Tensor,
            "{self.config.head_k_dim}*{self.num_local_k_heads} 1 {self.config.conv_kernel_size}",
        ],
        k_conv1d_weight: Float[
            Tensor,
            "{self.config.head_k_dim}*{self.num_local_k_heads} 1 {self.config.conv_kernel_size}",
        ],
        v_conv1d_weight: Float[
            Tensor,
            "{self.config.head_v_dim}*{self.num_local_v_heads} 1 {self.config.conv_kernel_size}",
        ],
        xb: Float[Tensor, "t {self.config.head_k_dim}*{self.num_local_k_heads}"],
        xw: Float[Tensor, "t {self.config.head_v_dim}*{self.num_local_v_heads}"],
        alpha: Float[Tensor, "t {self.config.head_k_dim}*{self.num_local_k_heads}"],
        a_log_bias: Float[Tensor, " {self.num_local_k_heads}"],
        dt_bias: Float[Tensor, " {self.config.head_k_dim}*{self.num_local_k_heads}"],
        state_cache: AttentionStateCache | None = None,
        training: bool = True,
    ) -> Float[Tensor, "t {self.num_local_v_heads} {self.config.head_v_dim}"]:
        b_t = xb.sigmoid()
        w_t = xw.sigmoid()

        if self.cp_mesh is not None:
            if state_cache is not None:
                raise NotImplementedError("GDN-2 state cache is not supported with CP")
            cp_context = build_cp_context(
                cu_seqlens=sequence_data.offsets,
                group=self.cp_mesh.get_group(),
                conv1d_kernel_size=self.config.conv_kernel_size,
                cu_seqlens_cpu=sequence_data.offsets_cpu,
            )
        else:
            cp_context = None

        q_conv_state, k_conv_state, v_conv_state, recurrent_state = (
            state_cache.require_linear()
            if state_cache is not None
            else (None, None, None, None)
        )
        xq, new_q_conv_state = apply_conv(
            xq,
            q_conv1d_weight,
            sequence_data,
            cp_context,
            q_conv_state,
        )
        xk, new_k_conv_state = apply_conv(
            xk,
            k_conv1d_weight,
            sequence_data,
            cp_context,
            k_conv_state,
        )
        xv, new_v_conv_state = apply_conv(
            xv,
            v_conv1d_weight,
            sequence_data,
            cp_context,
            v_conv_state,
        )

        alpha = reshape_heads(alpha, self.num_local_k_heads, self.config.head_k_dim)
        xq = reshape_heads(xq, self.num_local_k_heads, self.config.head_k_dim)
        xk = reshape_heads(xk, self.num_local_k_heads, self.config.head_k_dim)
        b_t = reshape_heads(b_t, self.num_local_k_heads, self.config.head_k_dim)
        xv = reshape_heads(xv, self.num_local_v_heads, self.config.head_v_dim)
        w_t = reshape_heads(w_t, self.num_local_v_heads, self.config.head_v_dim)

        a_log_bias = a_log_bias.float()
        dt_bias = dt_bias.float().view(self.num_local_k_heads, self.config.head_k_dim)

        if self.num_local_k_heads < self.num_local_v_heads:
            num_heads_ratio = self.num_local_v_heads // self.num_local_k_heads

            alpha, xq, xk, b_t = (
                torch.repeat_interleave(x, repeats=num_heads_ratio, dim=-2)
                for x in (alpha, xq, xk, b_t)
            )
            a_log_bias = torch.repeat_interleave(
                a_log_bias, repeats=num_heads_ratio, dim=0
            )
            dt_bias = torch.repeat_interleave(dt_bias, repeats=num_heads_ratio, dim=0)

        if self.allow_neg_eigval:
            b_t = b_t * 2.0

        dt_bias = dt_bias.reshape(-1)

        # The recurrent kernel has no backward or CP support.
        use_fused_recurrent = (
            sequence_data.max_length <= _FUSED_RECURRENT_MAX_LEN
            and not training
            and not torch.is_grad_enabled()
            and cp_context is None
        )
        if use_fused_recurrent:
            x, new_recurrent_state = fused_recurrent_gdn2(
                q=xq,
                k=xk,
                v=xv,
                g=alpha.unsqueeze(0),
                b=b_t.unsqueeze(0),
                w=w_t.unsqueeze(0),
                A_log=a_log_bias,
                dt_bias=dt_bias,
                initial_state=recurrent_state,
                output_final_state=state_cache is not None,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                cu_seqlens=sequence_data.offsets,
                lower_bound=self.lower_bound,
            )
        else:
            x, new_recurrent_state = chunk_gdn2(
                q=xq,
                k=xk,
                v=xv,
                g=alpha.unsqueeze(0),
                b=b_t.unsqueeze(0),
                w=w_t.unsqueeze(0),
                A_log=a_log_bias,
                dt_bias=dt_bias,
                initial_state=recurrent_state,
                output_final_state=state_cache is not None,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                cu_seqlens=sequence_data.offsets,
                cu_seqlens_cpu=sequence_data.offsets_cpu,
                cp_context=cp_context,
                safe_gate=self.safe_gate,
                lower_bound=self.lower_bound,
            )

        if state_cache is not None:
            update_state_cache(state_cache.q_conv, new_q_conv_state)
            update_state_cache(state_cache.k_conv, new_k_conv_state)
            update_state_cache(state_cache.v_conv, new_v_conv_state)
            update_state_cache(state_cache.recurrent, new_recurrent_state)

        return cast("Tensor", x.squeeze(0))
