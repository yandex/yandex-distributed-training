# flake8: noqa: F722
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, cast

import torch
from beartype import beartype
from fla.ops.kda import chunk_kda
from jaxtyping import Float, jaxtyped
from torch import Tensor

from ydt_core.data.batch import SequenceData
from ydt_core.nn.modules.attention._base import AttentionStateCache
from ydt_core.nn.modules.attention.delta_rule import (
    apply_conv,
    reshape_heads,
    update_state_cache,
)

if TYPE_CHECKING:
    from ydt_core.nn.modules.attention.kda import (
        KimiGatedDeltaNet,
        KimiGatedDeltaNetConfigBase,
    )


class KimiGatedDeltaRuleBase(ABC):
    def __init__(
        self,
        config: 'KimiGatedDeltaNetConfigBase["KimiGatedDeltaNet"]',
    ) -> None:
        self.config = config
        self.allow_neg_eigval = config.allow_neg_eigval
        self.num_local_k_heads = self.config.num_k_heads
        self.num_local_v_heads = self.config.num_v_heads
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
        alpha: Float[Tensor, "t {self.config.head_k_dim}*{self.num_local_k_heads}"],
        beta: Float[Tensor, "t {self.num_local_k_heads}"],
        a_log_bias: Float[Tensor, " {self.num_local_k_heads}"],
        dt_bias: Float[Tensor, " {self.config.head_k_dim}*{self.num_local_k_heads}"],
        state_cache: AttentionStateCache | None = None,
    ) -> Float[Tensor, "t {self.num_local_v_heads} {self.config.head_v_dim}"]: ...


class FLAKimiGatedDeltaRule(KimiGatedDeltaRuleBase):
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
        alpha: Float[Tensor, "t {self.config.head_k_dim}*{self.num_local_k_heads}"],
        beta: Float[Tensor, "t {self.num_local_k_heads}"],
        a_log_bias: Float[Tensor, " {self.num_local_k_heads}"],
        dt_bias: Float[Tensor, " {self.config.head_k_dim}*{self.num_local_k_heads}"],
        state_cache: AttentionStateCache | None = None,
    ) -> Float[Tensor, "t {self.num_local_v_heads} {self.config.head_v_dim}"]:
        beta = torch.sigmoid(beta.float())

        q_conv_state, k_conv_state, v_conv_state, recurrent_state = (
            state_cache.require_linear()
            if state_cache is not None
            else (None, None, None, None)
        )
        recurrent_state_for_kernel = (
            recurrent_state.float() if recurrent_state is not None else None
        )
        xq, new_q_conv_state = apply_conv(
            xq,
            q_conv1d_weight,
            sequence_data,
            initial_state=q_conv_state,
        )
        xk, new_k_conv_state = apply_conv(
            xk,
            k_conv1d_weight,
            sequence_data,
            initial_state=k_conv_state,
        )
        xv, new_v_conv_state = apply_conv(
            xv,
            v_conv1d_weight,
            sequence_data,
            initial_state=v_conv_state,
        )

        alpha = reshape_heads(alpha, self.num_local_k_heads, self.config.head_k_dim)
        xq = reshape_heads(xq, self.num_local_k_heads, self.config.head_k_dim)
        xk = reshape_heads(xk, self.num_local_k_heads, self.config.head_k_dim)
        xv = reshape_heads(xv, self.num_local_v_heads, self.config.head_v_dim)

        if self.allow_neg_eigval:
            beta = beta * 2.0

        x, new_recurrent_state = chunk_kda(
            q=xq,
            k=xk,
            v=xv,
            g=alpha.unsqueeze(0),
            beta=beta.unsqueeze(0),
            initial_state=recurrent_state_for_kernel,
            output_final_state=state_cache is not None,
            A_log=a_log_bias.float(),
            dt_bias=dt_bias.float(),
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            cu_seqlens=sequence_data.offsets,
            cu_seqlens_cpu=sequence_data.offsets_cpu,
            safe_gate=self.safe_gate,
            lower_bound=self.lower_bound,
        )

        if state_cache is not None:
            update_state_cache(state_cache.q_conv, new_q_conv_state)
            update_state_cache(state_cache.k_conv, new_k_conv_state)
            update_state_cache(state_cache.v_conv, new_v_conv_state)
            update_state_cache(state_cache.recurrent, new_recurrent_state)
        return cast("Tensor", x.squeeze(0))
