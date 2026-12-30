"""DeepSeek V4.1 text Engram with an FP32 gated memory update."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, ClassVar, Literal

import attrs
import torch
import tyro

from ydt_core.hf_format import HFFormat
from ydt_core.nn import flops
from ydt_core.nn.initialization import initialize_linear_normal
from ydt_core.nn.modules.linear import LinearWithResetParameters
from ydt_core.nn.modules.n_grams.deepseek.kernels.engram import gate_update
from ydt_core.nn.modules.n_grams.engram import (
    Engram,
    EngramConfigBase,
    fill_ngram_embedding_defaults,
)
from ydt_core.nn.modules.norm import GroupedRMSNorm

from .ngram_embedding import DeepSeekNgramEmbeddingConfig  # noqa: TC001

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .ngram_embedding import DeepSeekNgramEmbedding


@attrs.define
class DeepSeekEngramConfig(EngramConfigBase["DeepSeekEngram"]):
    type: ClassVar = "DeepSeekEngram"
    n_gram_embedding: DeepSeekNgramEmbeddingConfig = attrs.field(
        default=tyro.constructors.MISSING_NONPROP,
        converter=attrs.Converter(fill_ngram_embedding_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    gate_backend: Literal["torch", "tilelang"] = "torch"

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        """Count the fused E->(B+1)H projection and canonical gate dot products.

        Both gate backends use multiply-and-reduce, counted only in MFU.
        Hashing, lookup, normalization and pointwise work are excluded.
        """
        rows = sum(sequence_lengths)
        count = flops.linear(
            rows,
            self.n_gram_embedding.embedding_dim,
            (self.num_branches + 1) * self.hidden_size,
            precision=precision,
        )
        dot = flops.gemm(rows * self.num_branches, 1, self.hidden_size)
        count += flops.FlopCount(model=flops.PrecisionFlops(bf16=3 * dot))
        return count + self.n_gram_embedding.flops_per_batch(
            sequence_lengths, precision=precision
        )

    def build_module(
        self, *, ple_layer_index: int = 0, layer_id: int | None = None
    ) -> DeepSeekEngram:
        return DeepSeekEngram(self, ple_layer_index=ple_layer_index, layer_id=layer_id)


class DeepSeekEngram(Engram):
    hf_prefix = "engram."
    residual_dtype = torch.float32
    n_gram_embedding: DeepSeekNgramEmbedding
    _hf_mapping: ClassVar[dict[str, str]] = {
        "embed.weight": "n_gram_embedding.embedding.weight",
        "wkv.weight": "wkv.weight",
        "q_weight": "hidden_states_norm.weight",
        "k_weight": "key_norm.weight",
    }

    def __init__(
        self,
        config: DeepSeekEngramConfig,
        *,
        ple_layer_index: int = 0,
        layer_id: int | None = None,
    ) -> None:
        if config.gate_backend == "tilelang" and config.num_branches not in (
            1,
            2,
            4,
            8,
        ):
            raise ValueError(
                "TileLang Engram gate requires num_branches in (1, 2, 4, 8) "
                "and a residual policy providing the same number of streams"
            )
        super().__init__(config)
        self.config = config
        self.n_gram_embedding = config.n_gram_embedding.build_module(
            ple_layer_index=ple_layer_index, layer_id=layer_id
        )
        self.per_head_projections = {
            "wkv.weight": (1, self.n_gram_embedding.num_hash_heads),
        }
        self.hidden_states_norm = config.hidden_states_norm.build_module()
        self.key_norm = config.key_norm.build_module()
        if config.gate_backend == "tilelang":
            for name in ("hidden_states_norm", "key_norm"):
                norm = getattr(self, name)
                if not isinstance(norm, GroupedRMSNorm):
                    raise TypeError(
                        "Current TileLang DeepSeek Engram implementation requires "
                        f"{name} to be GroupedRMSNorm, not {type(norm).__name__}"
                    )
        self.wkv = LinearWithResetParameters(
            self.n_gram_embedding.embedding_size,
            self.streams_size + self.hidden_size,
            bias=False,
            reset_parameters_fn=functools.partial(
                initialize_linear_normal, std=config.initialization.input_std
            ),
        )

    def _memory_update(
        self,
        hidden_states: torch.Tensor,
        n_gram_embedding: torch.Tensor,
        sequence_offsets: torch.Tensor,
        *,
        is_prefill: bool,
        update_history: bool,
    ) -> torch.Tensor:
        if hidden_states.shape[-1] != self.streams_size:
            raise ValueError(
                f"DeepSeek Engram expects residual width {self.streams_size} "
                f"({self.num_branches} streams of hidden_size={self.hidden_size}), "
                f"got {hidden_states.shape[-1]}"
            )
        kv = torch.unflatten(
            self.wkv(n_gram_embedding), -1, (self.num_branches + 1, self.hidden_size)
        )
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            h = hidden_states.float().reshape(-1, self.num_branches, self.hidden_size)
            if self.config.gate_backend == "tilelang":
                query_weight = self.hidden_states_norm.weight.float()
                key_weight = self.key_norm.weight.float()
                if self.config.hidden_states_norm.zero_centered:
                    query_weight = query_weight + 1
                if self.config.key_norm.zero_centered:
                    key_weight = key_weight + 1
                return gate_update(
                    h,
                    kv,
                    query_weight,
                    key_weight,
                    self.config.hidden_states_norm.eps,
                    self.config.key_norm.eps,
                ).reshape_as(hidden_states)
            key, value = kv[..., :-1, :].float(), kv[..., -1, :].float()
            h_norm = self.hidden_states_norm(h.flatten(-2)).reshape_as(h)
            key_norm = self.key_norm(key.flatten(-2)).reshape_as(key)
            dot = (h_norm * key_norm).sum(-1) * self.hidden_size**-0.5
            gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
            return (gate.unsqueeze(-1) * value.unsqueeze(-2)).reshape_as(hidden_states)

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, torch.Tensor]:
        result = {
            local: state_dict[hf]
            for hf, local in self._hf_mapping.items()
            if hf in state_dict
        }
        # Vocab-parallel HF loading converts embedding views separately.
        if "wkv.weight" in state_dict:
            hashing = self.n_gram_embedding.hash_module
            result.update(
                {
                    f"n_gram_embedding.hash_module.{key}": value
                    for key, value in hashing.checkpoint_state_dict(
                        state_dict["wkv.weight"].device
                    ).items()
                }
            )
        return result

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, torch.Tensor]:
        return {
            hf: state_dict[local]
            for hf, local in self._hf_mapping.items()
            if local in state_dict
        }

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> tuple[str, ...]:
        return tuple(self._hf_mapping)
