# flake8: noqa: F722
from typing import cast, override

import torch
from beartype import beartype
from jaxtyping import Float, jaxtyped
from torch import Tensor
from torch.distributed._functional_collectives import (
    all_to_all_single_autograd,
    wait_tensor,
)
from torch.distributed.device_mesh import DeviceMesh

from ydt_core.data.batch import SequenceData
from ydt_core.nn.modules.attention._base import AttentionStateCache
from ydt_core.nn.modules.attention.delta_rule import (
    GatedDeltaRuleBase,
)
from ydt_core.nn.modules.attention.delta_rule_2 import GatedDeltaRule2Base
from ydt_core.nn.modules.attention.kimi_delta_rule import KimiGatedDeltaRuleBase
from ydt_core.nn.modules.attention.mask import AttentionMask
from ydt_core.nn.modules.attention.sdpa import SDPABase, repeat_heads


def wait_tensors(xs: list[Tensor]) -> list[Tensor]:
    if torch.compiler.is_compiling():
        return xs
    return [cast("Tensor", wait_tensor(x)) for x in xs]  # type: ignore[no-untyped-call]


def split_cat(
    repeated_arg: torch.Tensor, n_heads: int, dim1: int, dim2: int
) -> torch.Tensor:
    split_tensors = torch.split(repeated_arg, n_heads, dim=dim1)
    concat_tensor = torch.cat(split_tensors, dim=dim2)
    return concat_tensor


def repeat_conv_weights(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x

    num_k_heads, head_k_dim, *postfix = x.shape
    x = x.unsqueeze(1).expand(num_k_heads, n_rep, head_k_dim, *postfix)
    return x.reshape(num_k_heads * n_rep, head_k_dim, *postfix)


class UlyssesSDPA(SDPABase):
    """Context-parallel SDPA wrapping another SDPA with Ulysses all-to-all."""

    supports_sinks = True
    supports_sliding_window = True

    def __init__(self, inner_sdpa: SDPABase, cp_mesh: DeviceMesh) -> None:
        self.inner_sdpa = inner_sdpa
        super().__init__(inner_sdpa.config)
        self.attention_mask_config = inner_sdpa.attention_mask_config
        # This is needed for jaxtyping
        inner_sdpa.n_heads = self.config.n_heads // cp_mesh.size()
        inner_sdpa.n_kv_heads = max(1, self.config.n_kv_heads // cp_mesh.size())
        self.cp_mesh = cp_mesh

    @property
    def requires_attention_mask(self) -> bool:
        return self.inner_sdpa.requires_attention_mask

    @jaxtyped(typechecker=beartype)
    def __call__(
        self,
        xq: Float[Tensor, "t {self.n_heads} {self.config.head_dim}"],
        xk: Float[Tensor, "kv_t {self.n_kv_heads} {self.config.head_dim}"],
        xv: Float[Tensor, "kv_t {self.n_kv_heads} {self.value_head_dim}"],
        sequence_data: SequenceData,
        kv_sequence_data: SequenceData,
        attention_mask: AttentionMask | None = None,
        *,
        dropout_p: float = 0.0,
        sinks: Float[Tensor, " {self.n_heads}"] | None = None,
    ) -> Float[Tensor, "t {self.n_heads} {self.value_head_dim}"]:
        if dropout_p != 0.0:
            raise ValueError("UlyssesSDPA does not support attention dropout.")

        new_qkv: list[Tensor] = []
        self.validate_sinks(sinks)
        cp_world_size = self.cp_mesh.size()
        assert xq.shape[1] >= cp_world_size, "n_heads must be >= world_size"
        for arg in (xq, xk, xv):
            n_heads = arg.shape[1]
            repeated_arg = arg
            if cp_world_size > n_heads:
                assert cp_world_size % n_heads == 0, (
                    "Context parallel size must be divisible by num of kv-heads for GQA"
                )
                n_rep = cp_world_size // n_heads
                n_heads *= n_rep
                repeated_arg = repeat_heads(repeated_arg, n_rep)
            else:
                assert n_heads % cp_world_size == 0, (
                    "n_heads must be divisible by world_size"
                )
            n_heads = n_heads // cp_world_size
            concat_tensor = split_cat(repeated_arg, n_heads, 1, 0)
            new_arg = all_to_all_single_autograd(
                concat_tensor, None, None, self.cp_mesh.get_group()
            )
            new_qkv.append(new_arg)
        new_xq, new_xk, new_xv = wait_tensors(new_qkv)
        # The all-to-all partitions query heads; sinks follow the same partition.
        output = self.inner_sdpa(
            new_xq,
            new_xk,
            new_xv,
            sequence_data=sequence_data,
            kv_sequence_data=kv_sequence_data,
            attention_mask=attention_mask,
            sinks=(
                sinks.chunk(cp_world_size)[self.cp_mesh.get_local_rank()]
                if sinks is not None
                else None
            ),
        )
        seq_len = output.shape[0]
        assert seq_len % self.cp_mesh.size() == 0, (
            "seq_len must be divisible by world_size"
        )
        new_output = all_to_all_single_autograd(
            output, None, None, self.cp_mesh.get_group()
        )
        if not torch.compiler.is_compiling():
            new_output = cast("Tensor", wait_tensor(new_output))  # type: ignore[no-untyped-call]
        return split_cat(new_output, seq_len // cp_world_size, 0, 1)


class UlyssesGatedDeltaRule(GatedDeltaRuleBase):
    """Context-parallel SDPA wrapping another SDPA with Ulysses all-to-all."""

    def __init__(
        self, inner_gated_delta_rule: GatedDeltaRuleBase, cp_mesh: DeviceMesh
    ) -> None:
        super().__init__(inner_gated_delta_rule.config)
        # This is needed for jaxtyping
        inner_gated_delta_rule.num_local_v_heads = (
            self.config.num_v_heads // cp_mesh.size()
        )
        inner_gated_delta_rule.num_local_k_heads = max(
            1, self.config.num_k_heads // cp_mesh.size()
        )

        self.inner_gated_delta_rule = inner_gated_delta_rule
        self.cp_mesh: DeviceMesh = cp_mesh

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
        if state_cache is not None:
            raise NotImplementedError("GDN state cache is not supported with CP")
        xq = xq.view((*xq.shape[:-1], self.config.num_k_heads, self.config.head_k_dim))
        xk = xk.view((*xk.shape[:-1], self.config.num_k_heads, self.config.head_k_dim))
        xv = xv.view((*xv.shape[:-1], self.config.num_v_heads, self.config.head_v_dim))

        new_qkvab = []
        assert xv.shape[-2] >= self.cp_mesh.size(), (
            "num_v_heads must be greater than world_size"
        )
        cp_world_size = self.cp_mesh.size()
        cp_rank = self.cp_mesh.get_local_rank()
        for arg, head_axis in ((xq, -2), (xk, -2), (xv, -2), (alpha, -1), (beta, -1)):
            n_heads = arg.shape[head_axis]
            repeated_arg = arg
            if cp_world_size > n_heads:
                assert cp_world_size % n_heads == 0, (
                    "Context parallel size must be divisible by num of qk-heads for GDN"
                )
                n_rep = cp_world_size // n_heads
                n_heads *= n_rep

                repeated_arg = repeat_heads(repeated_arg, n_rep)
            else:
                assert n_heads % cp_world_size == 0, (
                    "n_heads must be divisible by world_size"
                )

            n_local_heads = n_heads // cp_world_size
            concat_tensor = split_cat(repeated_arg, n_local_heads, head_axis, 0)

            new_arg = all_to_all_single_autograd(
                concat_tensor, None, None, self.cp_mesh.get_group()
            )
            new_qkvab.append(new_arg)

        if cp_world_size > self.config.num_k_heads:
            q_conv1d_weight = q_conv1d_weight.view(
                self.config.num_k_heads,
                self.config.head_k_dim,
                1,
                self.config.conv_kernel_size,
            )
            k_conv1d_weight = k_conv1d_weight.view(
                self.config.num_k_heads,
                self.config.head_k_dim,
                1,
                self.config.conv_kernel_size,
            )

            n_rep = cp_world_size // self.config.num_k_heads
            q_conv1d_weight = repeat_conv_weights(q_conv1d_weight, n_rep)
            k_conv1d_weight = repeat_conv_weights(k_conv1d_weight, n_rep)

            q_conv1d_weight = q_conv1d_weight.view(-1, 1, self.config.conv_kernel_size)
            k_conv1d_weight = k_conv1d_weight.view(-1, 1, self.config.conv_kernel_size)

        new_xq, new_xk, new_xv, new_alpha, new_beta = wait_tensors(new_qkvab)
        new_xq = new_xq.view((*new_xq.shape[:-2], -1))
        new_xk = new_xk.view((*new_xk.shape[:-2], -1))
        new_xv = new_xv.view((*new_xv.shape[:-2], -1))

        output = self.inner_gated_delta_rule(
            new_xq,
            new_xk,
            new_xv,
            sequence_data,
            q_conv1d_weight.chunk(cp_world_size)[cp_rank],
            k_conv1d_weight.chunk(cp_world_size)[cp_rank],
            v_conv1d_weight.chunk(cp_world_size)[cp_rank],
            new_alpha,
            new_beta,
            a_log_bias.chunk(cp_world_size)[cp_rank],
            dt_bias.chunk(cp_world_size)[cp_rank],
            attention_mask=attention_mask,
        )

        seq_len = output.shape[0]
        assert seq_len % self.cp_mesh.size() == 0, (
            "seq_len must be divisible by world_size"
        )
        new_output = all_to_all_single_autograd(
            output, None, None, self.cp_mesh.get_group()
        )
        if not torch.compiler.is_compiling():
            new_output = wait_tensor(new_output)  # type: ignore[no-untyped-call]
        # have to split and concat because all_to_all_single only works across the first dimension
        return split_cat(new_output, seq_len // cp_world_size, 0, 1)


class UlyssesGatedDeltaRule2(GatedDeltaRule2Base):
    """Context-parallel GDN-2 using Ulysses all-to-all."""

    def __init__(
        self, inner_gated_delta_rule: GatedDeltaRule2Base, cp_mesh: DeviceMesh
    ) -> None:
        super().__init__(inner_gated_delta_rule.config)
        cp_world_size = cp_mesh.size()
        assert self.config.num_v_heads % cp_world_size == 0, (
            "num_v_heads must be divisible by world_size"
        )
        assert self.config.num_v_heads >= cp_world_size, (
            "num_v_heads must be greater than or equal to world_size"
        )
        assert (
            self.config.num_k_heads % cp_world_size == 0
            or cp_world_size % self.config.num_k_heads == 0
        ), "num_k_heads and world_size must divide one another"
        assert self.config.num_v_heads % self.config.num_k_heads == 0, (
            "num_v_heads must be divisible by num_k_heads"
        )
        inner_gated_delta_rule.num_local_v_heads = (
            self.config.num_v_heads // cp_world_size
        )
        inner_gated_delta_rule.num_local_k_heads = max(
            1, self.config.num_k_heads // cp_world_size
        )
        self.inner_gated_delta_rule = inner_gated_delta_rule
        self.cp_mesh: DeviceMesh = cp_mesh

    def _shard_key_parameter(self, x: Tensor) -> Tensor:
        heads = x.reshape(self.config.num_k_heads, -1)
        if self.cp_mesh.size() > self.config.num_k_heads:
            heads = heads.repeat_interleave(
                self.cp_mesh.size() // self.config.num_k_heads, dim=0
            )
        return heads.chunk(self.cp_mesh.size())[self.cp_mesh.get_local_rank()].reshape(
            -1, *x.shape[1:]
        )

    @override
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
        if state_cache is not None:
            raise NotImplementedError("GDN-2 state cache is not supported with CP")

        cp_world_size = self.cp_mesh.size()
        cp_rank = self.cp_mesh.get_local_rank()
        exchanged = []
        for arg, num_heads, head_dim in (
            (xq, self.config.num_k_heads, self.config.head_k_dim),
            (xk, self.config.num_k_heads, self.config.head_k_dim),
            (xv, self.config.num_v_heads, self.config.head_v_dim),
            (xb, self.config.num_k_heads, self.config.head_k_dim),
            (xw, self.config.num_v_heads, self.config.head_v_dim),
            (alpha, self.config.num_k_heads, self.config.head_k_dim),
        ):
            head_arg = arg.view(*arg.shape[:-1], num_heads, head_dim)
            if num_heads < cp_world_size:
                head_arg = repeat_heads(head_arg, cp_world_size // num_heads)
            num_local_heads = max(1, num_heads // cp_world_size)
            exchanged.append(
                all_to_all_single_autograd(
                    split_cat(head_arg, num_local_heads, -2, 0),
                    None,
                    None,
                    self.cp_mesh.get_group(),
                )
            )
        new_xq, new_xk, new_xv, new_xb, new_xw, new_alpha = (
            arg.flatten(-2) for arg in wait_tensors(exchanged)
        )
        output = self.inner_gated_delta_rule(
            new_xq,
            new_xk,
            new_xv,
            sequence_data,
            self._shard_key_parameter(q_conv1d_weight),
            self._shard_key_parameter(k_conv1d_weight),
            v_conv1d_weight.chunk(cp_world_size)[cp_rank],
            new_xb,
            new_xw,
            new_alpha,
            self._shard_key_parameter(a_log_bias),
            self._shard_key_parameter(dt_bias),
            training=training,
        )
        seq_len = output.shape[0]
        assert seq_len % cp_world_size == 0, "seq_len must be divisible by world_size"
        new_output = all_to_all_single_autograd(
            output, None, None, self.cp_mesh.get_group()
        )
        if not torch.compiler.is_compiling():
            new_output = cast("Tensor", wait_tensor(new_output))  # type: ignore[no-untyped-call]
        return split_cat(new_output, seq_len // cp_world_size, 0, 1)


class UlyssesKimiGatedDeltaRule(KimiGatedDeltaRuleBase):
    """Context-parallel KDA using Ulysses all-to-all."""

    def __init__(
        self, inner_kimi_gated_delta_rule: KimiGatedDeltaRuleBase, cp_mesh: DeviceMesh
    ) -> None:
        super().__init__(inner_kimi_gated_delta_rule.config)
        inner_kimi_gated_delta_rule.num_local_v_heads = (
            self.config.num_v_heads // cp_mesh.size()
        )
        inner_kimi_gated_delta_rule.num_local_k_heads = max(
            1, self.config.num_k_heads // cp_mesh.size()
        )

        self.inner_kimi_gated_delta_rule = inner_kimi_gated_delta_rule
        self.cp_mesh = cp_mesh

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
        if state_cache is not None:
            raise NotImplementedError("KDA state cache is not supported with CP")

        cp_world_size = self.cp_mesh.size()
        cp_rank = self.cp_mesh.get_local_rank()
        assert self.config.num_v_heads >= cp_world_size, (
            "num_v_heads must be greater than or equal to world_size"
        )
        assert self.config.num_v_heads % cp_world_size == 0, (
            "num_v_heads must be divisible by world_size"
        )
        # FIXME: Support replicated key heads and remove this once chunk_kda
        # supports num_k_heads < num_v_heads.
        assert self.config.num_k_heads >= cp_world_size, (
            "num_k_heads must be greater than or equal to world_size"
        )
        assert self.config.num_k_heads % cp_world_size == 0, (
            "num_k_heads must be divisible by world_size"
        )

        xq = xq.view(*xq.shape[:-1], self.config.num_k_heads, self.config.head_k_dim)
        xk = xk.view(*xk.shape[:-1], self.config.num_k_heads, self.config.head_k_dim)
        xv = xv.view(*xv.shape[:-1], self.config.num_v_heads, self.config.head_v_dim)
        alpha = alpha.view(
            *alpha.shape[:-1], self.config.num_k_heads, self.config.head_k_dim
        )
        beta = beta.unsqueeze(-1)

        new_qkvab = []
        for arg in (xq, xk, xv, alpha, beta):
            n_heads = arg.shape[-2]
            concat_tensor = split_cat(arg, n_heads // cp_world_size, -2, 0)
            new_qkvab.append(
                all_to_all_single_autograd(
                    concat_tensor, None, None, self.cp_mesh.get_group()
                )
            )

        new_xq, new_xk, new_xv, new_alpha, new_beta = wait_tensors(new_qkvab)
        new_xq = new_xq.flatten(-2)
        new_xk = new_xk.flatten(-2)
        new_xv = new_xv.flatten(-2)
        new_alpha = new_alpha.flatten(-2)
        new_beta = new_beta.squeeze(-1)

        output = self.inner_kimi_gated_delta_rule(
            new_xq,
            new_xk,
            new_xv,
            sequence_data,
            q_conv1d_weight.chunk(cp_world_size)[cp_rank],
            k_conv1d_weight.chunk(cp_world_size)[cp_rank],
            v_conv1d_weight.chunk(cp_world_size)[cp_rank],
            new_alpha,
            new_beta,
            a_log_bias.chunk(cp_world_size)[cp_rank],
            dt_bias.chunk(cp_world_size)[cp_rank],
        )

        seq_len = output.shape[0]
        assert seq_len % cp_world_size == 0, "seq_len must be divisible by world_size"
        new_output = all_to_all_single_autograd(
            output, None, None, self.cp_mesh.get_group()
        )
        if not torch.compiler.is_compiling():
            new_output = wait_tensor(new_output)  # type: ignore[no-untyped-call]
        return split_cat(new_output, seq_len // cp_world_size, 0, 1)
