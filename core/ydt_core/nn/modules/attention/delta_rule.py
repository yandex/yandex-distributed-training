# flake8: noqa: F722
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, cast

import torch
from beartype import beartype
from fla.modules.conv.causal_conv1d import causal_conv1d
from fla.ops.cp.context import FLACPContext, build_cp_context
from fla.ops.gated_delta_rule import (
    chunk_gated_delta_rule as fla_chunk_gated_delta_rule,
)
from jaxtyping import Float, jaxtyped
from torch import Tensor
from torch.distributed.device_mesh import DeviceMesh

from ydt_core.data.attention_mask import AttentionMask
from ydt_core.data.batch import SequenceData
from ydt_core.device import has_cuda_capability
from ydt_core.nn.modules.attention._base import AttentionStateCache

if TYPE_CHECKING:
    from ydt_core.nn.modules.attention.gdn import GatedDeltaNet, GatedDeltaNetConfigBase


causal_conv1d = torch.compiler.disable(causal_conv1d)  # type: ignore[no-untyped-call]


def reshape_heads(x: Tensor, num_heads: int, head_dim: int) -> Tensor:
    return x.view(*x.shape[:-1], num_heads, head_dim)


def apply_conv(
    x: Tensor,
    weight: Tensor,
    sequence_data: SequenceData,
    cp_context: FLACPContext | None = None,
    initial_state: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    y, final_state = causal_conv1d(
        x=x.unsqueeze(0),
        weight=weight.squeeze(1),
        initial_state=initial_state,
        output_final_state=initial_state is not None,
        activation="silu",
        cu_seqlens=sequence_data.offsets,
        cu_seqlens_cpu=sequence_data.offsets_cpu,
        cp_context=cp_context,
    )
    return cast("Tensor", y), cast("Tensor | None", final_state)


def update_state_cache(cache: Tensor | None, state: Tensor | None) -> None:
    if cache is None or state is None:
        raise RuntimeError("Expected allocated cache and final state")
    with torch.no_grad():
        cache.copy_(state.to(dtype=cache.dtype))


class GatedDeltaRuleBase(ABC):
    def __init__(
        self,
        config: 'GatedDeltaNetConfigBase["GatedDeltaNet"]',
        cp_mesh: DeviceMesh | None = None,
    ) -> None:
        self.config = config
        self.num_local_k_heads = self.config.num_k_heads
        self.num_local_v_heads = self.config.num_v_heads
        self.cp_mesh = cp_mesh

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
        alpha: Float[Tensor, "t {self.num_local_v_heads}"],
        beta: Float[Tensor, "t {self.num_local_v_heads}"],
        a_log_bias: Float[Tensor, " {self.num_local_v_heads}"],
        dt_bias: Float[Tensor, " {self.num_local_v_heads}"],
        state_cache: AttentionStateCache | None = None,
        attention_mask: AttentionMask | None = None,
    ) -> Float[Tensor, "t {self.num_local_v_heads} {self.config.head_v_dim}"]: ...


class FLAGatedDeltaRule(GatedDeltaRuleBase):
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
        alpha: Float[Tensor, "t {self.num_local_v_heads}"],
        beta: Float[Tensor, "t {self.num_local_v_heads}"],
        a_log_bias: Float[Tensor, " {self.num_local_v_heads}"],
        dt_bias: Float[Tensor, " {self.num_local_v_heads}"],
        state_cache: AttentionStateCache | None = None,
        attention_mask: AttentionMask | None = None,
    ) -> Float[Tensor, "t {self.num_local_v_heads} {self.config.head_v_dim}"]:
        beta = torch.sigmoid(beta.float() if self.config.beta_in_fp32 else beta)

        if self.cp_mesh is not None:
            if state_cache is not None:
                raise NotImplementedError("GDN state cache is not supported with CP")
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

        xq = reshape_heads(xq, self.num_local_k_heads, self.config.head_k_dim)
        xk = reshape_heads(xk, self.num_local_k_heads, self.config.head_k_dim)
        xv = reshape_heads(xv, self.num_local_v_heads, self.config.head_v_dim)

        x, new_recurrent_state = fla_chunk_gated_delta_rule(
            q=xq,
            k=xk,
            v=xv,
            g=alpha.unsqueeze(0),
            beta=beta.unsqueeze(0),
            initial_state=recurrent_state,
            output_final_state=state_cache is not None,
            cu_seqlens=sequence_data.offsets,
            cu_seqlens_cpu=sequence_data.offsets_cpu,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            A_log=a_log_bias,
            dt_bias=dt_bias,
            cp_context=cp_context,
        )

        x = x.squeeze(0)
        if state_cache is not None:
            update_state_cache(state_cache.q_conv, new_q_conv_state)
            update_state_cache(state_cache.k_conv, new_k_conv_state)
            update_state_cache(state_cache.v_conv, new_v_conv_state)
            update_state_cache(state_cache.recurrent, new_recurrent_state)
        return cast("Tensor", x)


class FlashQLAGatedDeltaRule(GatedDeltaRuleBase):
    def __init__(
        self,
        config: 'GatedDeltaNetConfigBase["GatedDeltaNet"]',
    ) -> None:
        super().__init__(config)
        try:
            from flash_qla import (  # noqa: PLC0415
                chunk_gated_delta_rule as qla_chunk_gated_delta_rule,
            )
        except ModuleNotFoundError as error:
            if error.name != "flash_qla":
                raise
            raise ModuleNotFoundError(
                "FlashQLAGatedDeltaRule requires the `flash_qla` module."
            ) from error
        if not has_cuda_capability(9, 0):
            raise RuntimeError(
                "FlashQLAGatedDeltaRule requires a CUDA device "
                "with compute capability 9.0 or newer."
            )
        self._qla_chunk_gated_delta_rule = qla_chunk_gated_delta_rule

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
        alpha: Float[Tensor, "t {self.num_local_v_heads}"],
        beta: Float[Tensor, "t {self.num_local_v_heads}"],
        a_log_bias: Float[Tensor, " {self.num_local_v_heads}"],
        dt_bias: Float[Tensor, " {self.num_local_v_heads}"],
        state_cache: AttentionStateCache | None = None,
        attention_mask: AttentionMask | None = None,
    ) -> Float[Tensor, "t {self.num_local_v_heads} {self.config.head_v_dim}"]:
        assert state_cache is None, "FlashQLA does not support state cache"
        beta = torch.sigmoid(beta.float() if self.config.beta_in_fp32 else beta)
        alpha = -a_log_bias.float().exp() * torch.nn.functional.softplus(
            alpha.float() + dt_bias.float()
        )

        xq, _ = apply_conv(xq, q_conv1d_weight, sequence_data)
        xk, _ = apply_conv(xk, k_conv1d_weight, sequence_data)
        xv, _ = apply_conv(xv, v_conv1d_weight, sequence_data)

        xq = reshape_heads(xq, self.num_local_k_heads, self.config.head_k_dim)
        xk = reshape_heads(xk, self.num_local_k_heads, self.config.head_k_dim)
        xv = reshape_heads(xv, self.num_local_v_heads, self.config.head_v_dim)

        x, _ = self._qla_chunk_gated_delta_rule(
            q=xq,
            k=xk,
            v=xv,
            g=alpha.unsqueeze(0),
            beta=beta.unsqueeze(0),
            cu_seqlens=sequence_data.offsets,
            use_qk_l2norm_in_kernel=True,
            auto_cp=False,
        )

        return cast("Tensor", x.squeeze(0))
