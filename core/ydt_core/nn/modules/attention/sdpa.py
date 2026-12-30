# flake8: noqa: F722
import abc
from typing import TYPE_CHECKING, ClassVar, cast, overload

import torch
import torch.nn.functional as F  # noqa: N812
from beartype import beartype
from flash_attn import (  # type: ignore[import-untyped]
    flash_attn_varlen_func as flash_attn_2_varlen_func,
)
from flash_attn import (
    flash_attn_with_kvcache as flash_attn_2_with_kvcache,
)
from flash_attn.cute import (  # type: ignore[import-untyped]
    flash_attn_varlen_func as flash_attn_4_varlen_func,
)
from flash_attn_interface import (  # type: ignore[import-untyped]
    flash_attn_varlen_func as flash_attn_3_varlen_func,
)
from jaxtyping import Float
from torch import Tensor
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, flex_attention
from torch.nn.attention.varlen import varlen_attn

from ydt_core.data.batch import SequenceData
from ydt_core.device import is_blackwell, is_hopper
from ydt_core.jaxtyping import jaxtyped
from ydt_core.nn.modules.attention._base import AttentionStateCache
from ydt_core.nn.modules.attention.mask import (
    AttentionMask,
    AttentionMaskConfigBase,
    _SlidingWindowAttentionMaskConfig,
    as_flex_block_mask,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from ydt_core.nn.modules.attention.gqa import (
        GroupedQueryAttention,
        GroupedQueryAttentionConfigBase,
    )
    from ydt_core.nn.modules.attention.sparse_attention.attention import (
        SparseAttentionBase,
        SparseAttentionConfigBase,
    )


class SDPABase(abc.ABC):
    requires_equal_qkv_head_dim: ClassVar[bool] = False
    supports_sinks = False
    supports_sliding_window = False

    def __init__(
        self,
        config: "GroupedQueryAttentionConfigBase[GroupedQueryAttention] | SparseAttentionConfigBase[SparseAttentionBase]",
        *,
        defer_validation: bool = False,
    ) -> None:
        self.config = config
        self.attention_mask_config: AttentionMaskConfigBase = (
            config.attention_mask_config
        )
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.value_head_dim = (
            config.head_dim if config.mla is None else config.mla.v_head_dim
        )
        if self.requires_equal_qkv_head_dim and self.value_head_dim != config.head_dim:
            raise ValueError(
                f"{type(self).__name__} requires v_head_dim == head_dim; "
                f"got v_head_dim={self.value_head_dim}, head_dim={config.head_dim}"
            )
        if not defer_validation:
            self.validate_config()

    def validate_config(self) -> None:
        if self.config.learnable_sinks and not self.supports_sinks:
            raise ValueError(f"{type(self).__name__} does not support learnable sinks.")
        if self.config.sliding_window is not None and not self.supports_sliding_window:
            raise ValueError(f"{type(self).__name__} does not support sliding windows.")

    @property
    def window_size(self) -> tuple[int, int]:
        assert self.config.causal or self.config.sliding_window is None, (
            "Non-causal sliding-window attention is valid, but the current "
            "FA/varlen window adapter only implements causal windows."
        )
        left = (
            self.config.sliding_window - 1
            if self.config.sliding_window is not None
            else -1
        )
        return (left, 0 if self.config.causal else -1)

    def validate_sinks(self, sinks: Float[Tensor, " {self.n_heads}"] | None) -> None:
        if sinks is not None:
            if not self.supports_sinks:
                raise ValueError(
                    f"{type(self).__name__} does not support learnable sinks."
                )
            if sinks.shape != (self.n_heads,):
                raise ValueError(
                    f"Expected {self.n_heads} attention sinks, got {tuple(sinks.shape)}."
                )
        elif self.config.learnable_sinks:
            raise ValueError("Learnable-sink attention requires the sink tensor.")

    @property
    def requires_attention_mask(self) -> bool:
        return False

    @abc.abstractmethod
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
    ) -> Float[Tensor, "t {self.n_heads} {self.value_head_dim}"]: ...


class SDPAWithKVCacheBase(SDPABase, abc.ABC):
    @overload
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
    ) -> Float[Tensor, "t {self.n_heads} {self.value_head_dim}"]: ...

    @overload
    def __call__(
        self,
        xq: Float[Tensor, "t {self.n_heads} {self.config.head_dim}"],
        xk: Float[Tensor, "kv_t {self.n_kv_heads} {self.config.head_dim}"],
        xv: Float[Tensor, "kv_t {self.n_kv_heads} {self.value_head_dim}"],
        sequence_data: SequenceData,
        kv_sequence_data: SequenceData,
        *,
        state_cache: AttentionStateCache,
        attention_mask: AttentionMask | None = None,
        dropout_p: float = 0.0,
        sinks: Float[Tensor, " {self.n_heads}"] | None = None,
    ) -> Float[Tensor, "t {self.n_heads} {self.value_head_dim}"]: ...

    @abc.abstractmethod
    def __call__(
        self,
        xq: Float[Tensor, "t {self.n_heads} {self.config.head_dim}"],
        xk: Float[Tensor, "kv_t {self.n_kv_heads} {self.config.head_dim}"],
        xv: Float[Tensor, "kv_t {self.n_kv_heads} {self.value_head_dim}"],
        sequence_data: SequenceData,
        kv_sequence_data: SequenceData,
        attention_mask: AttentionMask | None = None,
        *,
        state_cache: AttentionStateCache | None = None,
        dropout_p: float = 0.0,
        sinks: Float[Tensor, " {self.n_heads}"] | None = None,
    ) -> Float[Tensor, "t {self.n_heads} {self.value_head_dim}"]: ...


def _reject_flex_attention_mask(attention_mask: AttentionMask | None) -> None:
    if attention_mask is not None:
        raise ValueError("Custom attention masks require FlexSDPA.")


def _torch_sdpa_with_prefix(
    xq: Tensor,
    xk: Tensor,
    xv: Tensor,
    sequence_data: SequenceData,
    kv_sequence_data: SequenceData,
    *,
    causal: bool,
    dropout_p: float = 0.0,
    scale: float | None = None,
) -> Tensor:
    q_lengths = sequence_data.lengths_cpu.tolist()
    kv_lengths = kv_sequence_data.lengths_cpu.tolist()
    outputs = []
    for query, key, value in zip(
        torch.split(xq, q_lengths),
        torch.split(xk, kv_lengths),
        torch.split(xv, kv_lengths),
        strict=True,
    ):
        mask = None
        if causal:
            q_positions = torch.arange(query.size(0), device=query.device)
            kv_positions = torch.arange(key.size(0), device=key.device)
            mask = kv_positions[None, :] <= (
                q_positions[:, None] + key.size(0) - query.size(0)
            )
        output = F.scaled_dot_product_attention(
            query=query.transpose(0, 1).unsqueeze(0),
            key=key.transpose(0, 1).unsqueeze(0),
            value=value.transpose(0, 1).unsqueeze(0),
            attn_mask=mask,
            is_causal=False,
            dropout_p=dropout_p,
            scale=scale,
        )
        outputs.append(output.squeeze(0).transpose(0, 1))
    return torch.cat(outputs, dim=0).contiguous()


class CompiledGroupedSDPA(SDPABase):
    """Compiled attention for uniform short sequences, without repeating KV heads."""

    def __call__(
        self,
        xq: Tensor,
        xk: Tensor,
        xv: Tensor,
        sequence_data: SequenceData,
        kv_sequence_data: SequenceData,
        attention_mask: AttentionMask | None = None,
        *,
        dropout_p: float = 0.0,
        sinks: Tensor | None = None,
    ) -> Tensor:
        _reject_flex_attention_mask(attention_mask)
        self.validate_sinks(sinks)
        num_sequences = len(sequence_data.lengths)
        length = sequence_data.max_length
        if (
            num_sequences == 0
            or length == 0
            or len(kv_sequence_data.lengths) != num_sequences
            or kv_sequence_data.max_length != length
            or len(xq) != num_sequences * length
            or len(xk) != num_sequences * length
            or len(xv) != num_sequences * length
        ):
            raise ValueError(
                "CompiledGroupedSDPA requires nonempty uniform Q/KV sequences of equal length"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("Query head count must be divisible by KV head count")
        return self._attention(
            xq, xk, xv, num_sequences, length, dropout_p
        ).contiguous()

    @torch.compile
    def _attention(
        self,
        xq: Tensor,
        xk: Tensor,
        xv: Tensor,
        num_sequences: int,
        length: int,
        dropout_p: float,
    ) -> Tensor:
        query = xq.reshape(
            num_sequences,
            length,
            self.n_kv_heads,
            self.n_heads // self.n_kv_heads,
            self.config.head_dim,
        )
        key = xk.reshape(num_sequences, length, self.n_kv_heads, self.config.head_dim)
        value = xv.reshape(num_sequences, length, self.n_kv_heads, self.value_head_dim)
        scores = torch.einsum("blhgd,bshd->bhlgs", query, key)
        scores = (
            scores / (self.config.head_dim**0.5)
            if self.config.softmax_scale is None
            else scores * self.config.softmax_scale
        )
        if self.config.causal:
            blocked = torch.ones(
                length, length, device=xq.device, dtype=torch.bool
            ).triu(1)
            scores = scores.masked_fill(blocked[None, None, :, None, :], -torch.inf)
        softmax_dtype = (
            torch.float32
            if scores.dtype in (torch.float16, torch.bfloat16)
            else scores.dtype
        )
        probabilities = scores.softmax(dim=-1, dtype=softmax_dtype).to(xq.dtype)
        probabilities = F.dropout(probabilities, p=dropout_p, training=dropout_p > 0.0)
        output = torch.einsum("bhlgs,bshd->blhgd", probabilities, value)
        return output.reshape(len(xq), self.n_heads, self.value_head_dim)


class TorchSDPA(SDPABase):
    # SDPA with jagged tensors doesn't support attn masks yet.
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
        self.validate_config()
        _reject_flex_attention_mask(attention_mask)
        self.validate_sinks(sinks)
        n_rep = self.n_heads // self.n_kv_heads

        xk = repeat_heads(xk, n_rep)
        xv = repeat_heads(xv, n_rep)

        if self.config.mla is not None and (
            xq.device.type == "cpu" or xq.size(0) != xk.size(0)
        ):
            return _torch_sdpa_with_prefix(
                xq,
                xk,
                xv,
                sequence_data,
                kv_sequence_data,
                causal=self.config.causal,
                dropout_p=dropout_p,
                scale=self.config.softmax_scale,
            )

        xq = torch.nested.nested_tensor_from_jagged(
            xq,
            offsets=sequence_data.offsets,
            min_seqlen=1,
            max_seqlen=sequence_data.max_length,
        )
        xk = torch.nested.nested_tensor_from_jagged(
            xk,
            offsets=kv_sequence_data.offsets,
            min_seqlen=1,
            max_seqlen=kv_sequence_data.max_length,
        )
        xv = torch.nested.nested_tensor_from_jagged(
            xv,
            offsets=kv_sequence_data.offsets,
            min_seqlen=1,
            max_seqlen=kv_sequence_data.max_length,
        )

        # jagged_scaled_dot_product_attention has it's own backend priority so setting
        # it here makes no sense
        # https://github.com/pytorch/pytorch/blob/b39813b4a04931682b0491adba2138d01d716d99/torch/nested/_internal/sdpa.py#L301
        x = (
            F.scaled_dot_product_attention(
                query=xq.transpose(1, 2),
                key=xk.transpose(1, 2),
                value=xv.transpose(1, 2),
                is_causal=self.config.causal,
                dropout_p=dropout_p,
                scale=self.config.softmax_scale,
            )
            .transpose(1, 2)
            .contiguous()
        )
        return x.values()


def repeat_heads(x: Tensor, n_rep: int) -> Tensor:
    """torch.repeat_interleave(x, dim=-2, repeats=n_rep)."""
    if n_rep == 1:
        return x
    *prefix, n_kv_heads, head_dim = x.shape
    x = x.unsqueeze(-2).expand(*prefix, n_kv_heads, n_rep, head_dim)
    return x.reshape(*prefix, n_kv_heads * n_rep, head_dim)


# A faster attention implementation that only supports fp16 and bf16
class VarlenSDPA(SDPABase):
    requires_equal_qkv_head_dim = True
    supports_sliding_window = True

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
            raise ValueError("VarlenSDPA does not support attention dropout.")
        _reject_flex_attention_mask(attention_mask)
        self.validate_sinks(sinks)
        x = varlen_attn(
            query=xq,
            key=xk,
            value=xv,
            cu_seq_q=sequence_data.offsets,
            cu_seq_k=kv_sequence_data.offsets,
            max_q=sequence_data.max_length,
            max_k=kv_sequence_data.max_length,
            window_size=self.window_size,
            enable_gqa=self.n_heads != self.n_kv_heads,
            scale=self.config.softmax_scale,
        )
        # As of now we don't need to return the LSE so we can just cast it to Tensor
        return cast("Tensor", x)


class Flash2SDPA(SDPAWithKVCacheBase):
    requires_equal_qkv_head_dim = True
    supports_sliding_window = True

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
        state_cache: AttentionStateCache | None = None,
        dropout_p: float = 0.0,
        sinks: Float[Tensor, " {self.n_heads}"] | None = None,
    ) -> Float[Tensor, "t {self.n_heads} {self.value_head_dim}"]:
        if state_cache is not None and dropout_p != 0.0:
            raise ValueError(
                "Flash2SDPA does not support attention dropout with KV cache."
            )
        _reject_flex_attention_mask(attention_mask)
        self.validate_sinks(sinks)
        if state_cache is not None:
            assert state_cache.sequence_data is not None
            k_cache, v_cache = state_cache.require_kv()
            n_heads, n_kv_heads, head_dim = (
                self.config.n_heads,
                self.config.n_kv_heads,
                self.config.head_dim,
            )
            x = flash_attn_2_with_kvcache(
                q=xq.view(len(sequence_data.lengths), -1, n_heads, head_dim),
                k_cache=k_cache.view(
                    len(state_cache.sequence_data.lengths), -1, n_kv_heads, head_dim
                ),
                v_cache=v_cache.view(
                    len(state_cache.sequence_data.lengths), -1, n_kv_heads, head_dim
                ),
                k=xk.view(len(kv_sequence_data.lengths), -1, n_kv_heads, head_dim),
                v=xv.view(len(kv_sequence_data.lengths), -1, n_kv_heads, head_dim),
                cache_seqlens=state_cache.sequence_data.lengths,
                causal=self.config.causal,
                num_splits=1,
                window_size=self.window_size,
                softmax_scale=self.config.softmax_scale,
            ).view_as(xq)
        else:
            x = flash_attn_2_varlen_func(
                q=xq,
                k=xk,
                v=xv,
                cu_seqlens_q=sequence_data.offsets,
                cu_seqlens_k=kv_sequence_data.offsets,
                max_seqlen_q=sequence_data.max_length,
                max_seqlen_k=kv_sequence_data.max_length,
                causal=self.config.causal,
                dropout_p=dropout_p,
                window_size=self.window_size,
                softmax_scale=self.config.softmax_scale,
            )
        return cast("Tensor", x)


class Flash3SDPA(SDPABase):
    supports_sliding_window = True

    def __init__(
        self,
        config: "GroupedQueryAttentionConfigBase[GroupedQueryAttention] | SparseAttentionConfigBase[SparseAttentionBase]",
    ) -> None:
        super().__init__(config)
        assert is_hopper(), "FA3 only works on Hopper"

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
            raise ValueError("Flash3SDPA does not support attention dropout.")
        _reject_flex_attention_mask(attention_mask)
        self.validate_sinks(sinks)
        x = flash_attn_3_varlen_func(
            q=xq,
            k=xk,
            v=xv,
            cu_seqlens_q=sequence_data.offsets,
            cu_seqlens_k=kv_sequence_data.offsets,
            max_seqlen_q=sequence_data.max_length,
            max_seqlen_k=kv_sequence_data.max_length,
            causal=self.config.causal,
            window_size=self.window_size,
            softmax_scale=self.config.softmax_scale,
        )
        # As of now we don't need to return the LSE so we can just cast it to Tensor
        return cast("Tensor", x)


class Flash4SDPA(SDPABase):
    supports_sinks = True
    supports_sliding_window = True

    def __init__(
        self,
        config: "GroupedQueryAttentionConfigBase[GroupedQueryAttention] | SparseAttentionConfigBase[SparseAttentionBase]",
    ) -> None:
        super().__init__(config)
        assert is_hopper() or is_blackwell(), "FA4 only works on Hopper or Blackwell"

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
            raise ValueError("Flash4SDPA does not support attention dropout.")
        _reject_flex_attention_mask(attention_mask)
        self.validate_sinks(sinks)
        x, _ = flash_attn_4_varlen_func(
            q=xq,
            k=xk,
            v=xv,
            cu_seqlens_q=sequence_data.offsets,
            cu_seqlens_k=kv_sequence_data.offsets,
            max_seqlen_q=sequence_data.max_length,
            max_seqlen_k=kv_sequence_data.max_length,
            causal=self.config.causal,
            window_size=(
                self.window_size if self.config.sliding_window is not None else (-1, -1)
            ),
            learnable_sink=sinks,
            softmax_scale=self.config.softmax_scale,
        )
        return cast("Tensor", x)


def _flex_attention_with_sinks(
    query: Float[Tensor, "1 n_heads q_t head_dim"],
    key: Float[Tensor, "1 n_kv_heads kv_t head_dim"],
    value: Float[Tensor, "1 n_kv_heads kv_t value_head_dim"],
    sinks: Float[Tensor, " {query.shape[1]}"],
    block_mask: BlockMask,
    enable_gqa: bool,
    scale: float | None = None,
) -> Float[Tensor, "1 n_heads q_t value_head_dim"]:
    output, auxiliary = flex_attention(
        query=query,
        key=key,
        value=value,
        block_mask=block_mask,
        enable_gqa=enable_gqa,
        scale=scale,
        return_aux=AuxRequest(lse=True),
        kernel_options={"BACKEND": "TRITON"},
    )
    assert auxiliary.lse is not None
    # LSE must remain differentiable: sinks change Q/K gradients too.
    return (
        output * torch.sigmoid(auxiliary.lse - sinks[None, :, None]).unsqueeze(-1)
    ).to(value.dtype)


class FlexSDPA(SDPAWithKVCacheBase):
    supports_sinks = True
    supports_sliding_window = True

    def __init__(
        self,
        config: "GroupedQueryAttentionConfigBase[GroupedQueryAttention] | SparseAttentionConfigBase[SparseAttentionBase]",
    ) -> None:
        super().__init__(config)
        if (window_size := config.sliding_window) is not None:
            self.attention_mask_config = _SlidingWindowAttentionMaskConfig(
                document_config=config.attention_mask_config,
                window_size=window_size,
            )
        self.flex_attention = torch.compile(flex_attention)
        self.flex_attention_with_sinks: Callable[..., Tensor] | None = None

    @property
    def requires_attention_mask(self) -> bool:
        return True

    @jaxtyped(typechecker=beartype)
    def include_and_update_kvcache(
        self,
        xk: Float[Tensor, "q_t {self.n_kv_heads} {self.config.head_dim}"],
        xv: Float[Tensor, "q_t {self.n_kv_heads} {self.value_head_dim}"],
        sequence_data: SequenceData,
        state_cache: AttentionStateCache,
    ) -> tuple[
        Float[Tensor, "kv_t {self.n_kv_heads} {self.config.head_dim}"],
        Float[Tensor, "kv_t {self.n_kv_heads} {self.value_head_dim}"],
    ]:
        """Return xk and xv with kvcache prefix added and make in-place update of state_cache with current xk and xv."""
        is_uninitialized = [
            state_cache.v is None,
            state_cache.k is None,
            state_cache.sequence_data is None,
        ]
        assert all(is_uninitialized) or not any(is_uninitialized), (
            "KVCache must either fully initialized or fully uninitialized"
        )

        if state_cache.k is None:
            dim = self.config.head_dim
            nh = self.config.n_kv_heads
            k_cache = xk.new_empty(size=[0, nh, dim])
            v_cache = xv.new_empty(size=[0, nh, self.value_head_dim])
            cache_sequence_data = SequenceData.from_lengths(
                torch.zeros_like(sequence_data.lengths_cpu)
            ).to(sequence_data.lengths.device)
        else:
            k_cache, v_cache = state_cache.require_kv()
            assert state_cache.sequence_data is not None
            cache_sequence_data = state_cache.sequence_data

        # in-place update state cache
        state_cache.k = torch.cat(
            [
                torch.cat([p1, p2], dim=0)
                for p1, p2 in zip(
                    torch.split(
                        k_cache, cache_sequence_data.lengths_cpu.tolist(), dim=0
                    ),
                    torch.split(xk, sequence_data.lengths_cpu.tolist(), dim=0),
                    strict=True,
                )
            ],
            dim=0,
        )
        state_cache.v = torch.cat(
            [
                torch.cat([p1, p2], dim=0)
                for p1, p2 in zip(
                    torch.split(
                        v_cache, cache_sequence_data.lengths_cpu.tolist(), dim=0
                    ),
                    torch.split(xv, sequence_data.lengths_cpu.tolist(), dim=0),
                    strict=True,
                )
            ],
            dim=0,
        )
        state_cache.sequence_data = SequenceData.from_lengths(
            cache_sequence_data.lengths_cpu + sequence_data.lengths_cpu
        ).to(sequence_data.lengths.device)

        return state_cache.k, state_cache.v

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
        state_cache: AttentionStateCache | None = None,
        dropout_p: float = 0.0,
        sinks: Float[Tensor, " {self.n_heads}"] | None = None,
    ) -> Float[Tensor, "t {self.n_heads} {self.value_head_dim}"]:
        if dropout_p != 0.0:
            raise ValueError("FlexSDPA does not support attention dropout.")
        self.validate_sinks(sinks)
        if state_cache is not None:
            xk, xv = self.include_and_update_kvcache(
                xk=xk,
                xv=xv,
                sequence_data=kv_sequence_data,
                state_cache=state_cache,
            )
            assert state_cache.sequence_data is not None
            kv_sequence_data = state_cache.sequence_data

        q_length = xq.shape[0]
        kv_length = xk.shape[0]
        if attention_mask is None:
            raise ValueError(
                "FlexSDPA requires an attention mask built before the attention "
                "stack forward."
            )
        block_mask = as_flex_block_mask(
            attention_mask,
            q_length=q_length,
            kv_length=kv_length,
        )

        # [t, nh, hd] -> [1, nh, t, hd] (add batch dim).
        query = xq.transpose(0, 1).unsqueeze(0)
        key = xk.transpose(0, 1).unsqueeze(0)
        value = xv.transpose(0, 1).unsqueeze(0)

        if sinks is not None:
            if torch.compiler.is_compiling():
                # The enclosing graph compiles this path; preserve the eager cache.
                flex_attention_with_sinks = _flex_attention_with_sinks
            else:
                if self.flex_attention_with_sinks is None:
                    self.flex_attention_with_sinks = torch.compile(
                        _flex_attention_with_sinks
                    )
                flex_attention_with_sinks = self.flex_attention_with_sinks
            output = flex_attention_with_sinks(
                query=query,
                key=key,
                value=value,
                sinks=sinks,
                block_mask=block_mask,
                enable_gqa=self.n_heads != self.n_kv_heads,
                scale=self.config.softmax_scale,
            )
        else:
            output = self.flex_attention(
                query=query,
                key=key,
                value=value,
                block_mask=block_mask,
                enable_gqa=self.n_heads != self.n_kv_heads,
                scale=self.config.softmax_scale,
            )

        # [1, nh, t, hd] -> [t, nh, hd]
        output = output.squeeze(0).transpose(0, 1).contiguous()
        return output
