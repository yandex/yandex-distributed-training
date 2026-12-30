"""Qwen Engram gating and causal convolution."""

from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING, ClassVar, Literal, Self

import attrs
import torch
import torch.nn as nn
import tyro
from torch.nn import functional

from ydt_core.adapters import get_named_parameters
from ydt_core.distributed.context_parallel.halo import prepare_left_halo
from ydt_core.experimental.optim.optimizers2d.param import Optimizer2DParam
from ydt_core.hf_format import HFFormat
from ydt_core.nn import flops
from ydt_core.nn.initialization import initialize_linear_normal
from ydt_core.nn.modules.linear import LinearWithResetParameters
from ydt_core.nn.modules.n_grams.engram import (
    Engram,
    EngramCompileConfig,
    EngramConfigBase,
    fill_engram_norm_defaults,
    fill_ngram_embedding_defaults,
)
from ydt_core.nn.modules.n_grams.qwen.kernels.causal_conv1d_kernel import (
    depthwise_causal_conv1d_triton,
)
from ydt_core.nn.modules.norm import GroupedRMSNormConfig  # noqa: TC001

from .ngram_embedding import QwenNGramEmbeddingConfig  # noqa: TC001

if TYPE_CHECKING:
    from collections.abc import Sequence

if TYPE_CHECKING:
    from collections.abc import Sequence

_MATRIX_WEIGHT_NDIM = 2
_CONV_WEIGHT_NDIM = 3


@attrs.define
class QwenEngramConfig(EngramConfigBase["QwenEngram"]):
    """Configuration for Engram module.

    Args:
        hidden_size: Hidden state dimension and default N-gram embedding size.
        vocab_size: Token vocabulary size passed to the N-gram embedding config.
        n_gram_embedding: Lookup configuration, including vocabulary and hash settings.
        num_branches: Number of residual streams, flattened into one tensor.
        conv_kernel_size: Kernel size for depthwise causal conv1d.
        conv_dilation: Dilation for depthwise causal conv1d.
        disable_conv: If True, disable the conv1d path.
        backend: Convolution implementation, either "triton" (default) or "torch".
    """

    type: ClassVar = "QwenEngram"

    # Required fields - set from external sources, not CLI
    n_gram_embedding: QwenNGramEmbeddingConfig = attrs.field(
        default=tyro.constructors.MISSING_NONPROP,
        converter=attrs.Converter(fill_ngram_embedding_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    # Integration parameters
    conv_kernel_size: int = attrs.field(default=4)
    conv_dilation: int = attrs.field(default=3)
    disable_conv: bool = attrs.field(default=False)
    backend: Literal["triton", "torch"] = "triton"

    # Norm and activation
    output_norm: GroupedRMSNormConfig = attrs.field(
        default=tyro.constructors.MISSING_NONPROP,
        converter=attrs.converters.optional(
            attrs.Converter(fill_engram_norm_defaults, takes_self=True)  # type: ignore[misc, call-overload]
        ),
    )

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        """Key/value linears E->BH and E->H cost 6NEH(B+1) forward+backward.

        E=embedding_dim, H=hidden_size, B=num_branches; gate dots add 6NBH.
        """
        rows = sum(sequence_lengths)
        dot = flops.gemm(rows * self.num_branches, 1, self.hidden_size)
        count = (
            flops.linear(
                rows,
                self.n_gram_embedding.embedding_dim,
                self.num_branches * self.hidden_size,
                precision=precision,
            )
            + flops.linear(
                rows,
                self.n_gram_embedding.embedding_dim,
                self.hidden_size,
                precision=precision,
            )
            + flops.FlopCount.at_precision(dot, 2 * dot, flops.DEFAULT_PRECISION)
        )
        return count + self.n_gram_embedding.flops_per_batch(
            sequence_lengths, precision=precision
        )

    def build_module(
        self, *, ple_layer_index: int = 0, layer_id: int | None = None
    ) -> QwenEngram:
        """Build Engram module from this config.

        Returns:
            Engram module.
        """
        return QwenEngram(self, ple_layer_index=ple_layer_index)


class QwenEngram(Engram):
    """Qwen memory layer returning an additive residual update."""

    hf_prefix = "ple."
    history_conv_input: torch.Tensor | None

    def __init__(self, config: QwenEngramConfig, *, ple_layer_index: int = 0) -> None:
        super().__init__(config)
        self.config = config
        self.conv_kernel_size = config.conv_kernel_size
        self.conv_dilation = config.conv_dilation
        self.disable_conv = config.disable_conv
        self.scale = math.sqrt(self.hidden_size)
        self.n_gram_embedding = config.n_gram_embedding.build_module(
            ple_layer_index=ple_layer_index
        )
        self.per_head_projections = {
            "key_projection.weight": (1, self.n_gram_embedding.num_hash_heads),
            "value_projection.weight": (1, self.n_gram_embedding.num_hash_heads),
        }
        self.hidden_states_norm = config.hidden_states_norm.build_module()
        self.key_norm = config.key_norm.build_module()
        self.output_norm = config.output_norm.build_module()
        self.key_projection = LinearWithResetParameters(
            self.n_gram_embedding.embedding_size,
            self.streams_size,
            bias=False,
            reset_parameters_fn=functools.partial(
                initialize_linear_normal, std=config.initialization.input_std
            ),
        )
        self.value_projection = LinearWithResetParameters(
            self.n_gram_embedding.embedding_size,
            self.hidden_size,
            bias=False,
            reset_parameters_fn=functools.partial(
                initialize_linear_normal, std=config.initialization.output_std
            ),
        )
        self.activation_fn = functional.silu
        self.backend = config.backend
        if self.disable_conv:
            self.register_parameter("conv_weight", None)
        else:
            self.conv = nn.Conv1d(
                in_channels=self.streams_size,
                out_channels=self.streams_size,
                kernel_size=self.conv_kernel_size,
                padding=(self.conv_kernel_size - 1) * self.conv_dilation,
                dilation=self.conv_dilation,
                groups=self.streams_size,
                bias=False,
            )
        self.register_buffer("history_conv_input", None, persistent=False)
        self.reset_parameters()

    def apply_compile(self, config: EngramCompileConfig) -> Self:
        if config.hidden_states_norm is not None:
            self.hidden_states_norm.apply_compile(config.hidden_states_norm)
        if config.key_norm is not None:
            self.key_norm.apply_compile(config.key_norm)
        if config.output_norm is not None:
            self.output_norm.apply_compile(config.output_norm)
        return super().apply_compile(config)

    def reset_parameters(self) -> None:
        if not self.disable_conv:
            nn.init.zeros_(self.conv.weight)
        if self.history_conv_input is not None:
            self.history_conv_input = torch.zeros_like(self.history_conv_input)

    def _prepare_conv_inputs_and_update_history(
        self,
        conv_input: torch.Tensor,  # [D, S]
        sequence_offsets: torch.Tensor,  # [num_sequences + 1]
        *,
        is_prefill: bool = True,
        update_history: bool = False,
        context: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepare combined conv_input with history and update history.

        Args:
            conv_input: Input tensor [D, S]
            sequence_offsets: Cumulative sequence lengths [num_sequences + 1]
            is_prefill: If True, clear history buffer
            update_history: Whether to save the new convolution history
            context: Differentiable CP history, used without modifying cached history

        Returns:
            Tuple of (combined_conv_input, input_dest_indices)
        """
        device = conv_input.device
        save_last_tokens = (self.conv_kernel_size - 1) * self.conv_dilation
        num_seqs = sequence_offsets.shape[0] - 1
        total_len = conv_input.shape[1]

        # Reset history if needed
        if is_prefill and context is None:
            self.history_conv_input = torch.zeros(
                (self.streams_size, num_seqs, save_last_tokens),
                dtype=conv_input.dtype,
                device=device,
            )

        # Compute new sequence_offsets with history
        shifts = torch.arange(num_seqs + 1, device=device) * save_last_tokens
        combined_sequence_offsets = sequence_offsets + shifts

        # Build destination indices for history
        hist_dest_indices = (
            combined_sequence_offsets[:-1].unsqueeze(1)
            + torch.arange(save_last_tokens, device=device).unsqueeze(0)
        ).flatten()

        # Build destination indices for input
        token_positions = torch.arange(total_len, device=device)
        seq_indices = torch.searchsorted(sequence_offsets, token_positions, right=True)
        input_dest_indices = token_positions + seq_indices * save_last_tokens

        # Combine history and input
        combined_conv_input = torch.empty(
            (self.streams_size, total_len + num_seqs * save_last_tokens),
            dtype=conv_input.dtype,
            device=device,
        )
        history = context
        if history is None:
            assert self.history_conv_input is not None
            self.history_conv_input = self.history_conv_input.detach()
            history = self.history_conv_input
        combined_conv_input[:, hist_dest_indices] = history.flatten(start_dim=1)
        combined_conv_input[:, input_dest_indices] = conv_input

        if update_history and context is None:
            new_history_indices = (
                combined_sequence_offsets[1:].unsqueeze(1)
                + torch.arange(save_last_tokens, device=device).unsqueeze(0)
                - save_last_tokens
            )
            self.history_conv_input = combined_conv_input[
                :, new_history_indices
            ].detach()

        return combined_conv_input.contiguous(), input_dest_indices

    def _memory_update(
        self,
        hidden_states: torch.Tensor,
        n_gram_embedding: torch.Tensor,
        sequence_offsets: torch.Tensor,
        *,
        is_prefill: bool,
        update_history: bool,
    ) -> torch.Tensor:
        cp_enabled = self.cp_mesh is not None and self.cp_mesh.size() > 1
        # Value projection
        v_t = self.value_projection(n_gram_embedding)

        k_t = self.key_projection(n_gram_embedding)
        h_norm = torch.unflatten(
            self.hidden_states_norm(hidden_states),
            -1,
            (self.num_branches, self.hidden_size),
        )
        k_norm = torch.unflatten(
            self.key_norm(k_t), -1, (self.num_branches, self.hidden_size)
        )
        dot = (h_norm * k_norm).sum(dim=-1) / self.scale
        dot = dot.abs().clamp_min(1e-6).sqrt() * dot.sign()
        alpha = torch.sigmoid(dot)
        v = (alpha.unsqueeze(-1) * v_t.unsqueeze(-2)).flatten(-2)

        # Output norm
        if self.disable_conv:
            return v

        v_norm = self.output_norm(v)  # [S, num_branches * D]

        conv_context = None
        if cp_enabled:
            assert self.cp_comm_group is not None
            width = (self.conv_kernel_size - 1) * self.conv_dilation
            v_norm, sequence_offsets, halo = prepare_left_halo(
                v_norm, sequence_offsets, width, self.cp_comm_group
            )
            conv_context = halo.permute(2, 0, 1)

        if self.backend == "triton":
            conv_output, new_history = depthwise_causal_conv1d_triton(
                v_norm,
                sequence_offsets,
                self.conv.weight,
                self.history_conv_input,
                kernel_size=self.conv_kernel_size,
                dilation=self.conv_dilation,
                is_prefill=is_prefill,
                update_history=update_history,
                context=conv_context,
            )

            if conv_context is None:
                self.history_conv_input = new_history.detach()

        elif self.backend == "torch":
            v_norm = v_norm.transpose(0, 1)

            # Prepare conv inputs with history
            combined_conv_input, input_indices = (
                self._prepare_conv_inputs_and_update_history(
                    v_norm,
                    sequence_offsets,
                    is_prefill=is_prefill,
                    update_history=update_history,
                    context=conv_context,
                )
            )

            # Depthwise causal conv1d
            conv_output = self.conv(combined_conv_input)

            # Extract relevant outputs
            conv_output = conv_output[:, input_indices].transpose(1, 0)  # [S, D]

        else:
            raise ValueError(
                f"Unsupported Engram convolution backend: {self.backend!r}"
            )

        # Apply activation
        residual = self.activation_fn(conv_output)

        # Combine with V
        output_states = residual + v  # [S, D]

        return output_states

    def transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, Optimizer2DParam]:
        result = super().transform_2d(state_dict)
        for key, value in state_dict.items():
            if key.startswith("conv.weight") and value.ndim == _CONV_WEIGHT_NDIM:
                shape_2d = (int(value.shape[0]), int(value.shape[2]))
                plain = value
                if hasattr(plain, "_local_tensor"):
                    # Sharded parameters only need the global shape for LR
                    # scaling; Muon reshapes the gathered gradient below.
                    plain = plain._local_tensor
                else:
                    plain = plain.reshape(shape_2d)
                result[key] = Optimizer2DParam(plain, shape=shape_2d)
        return result

    def reverse_transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        result = super().reverse_transform_2d(state_dict)
        for key, value in result.items():
            if key.startswith("conv.weight") and value.ndim == _MATRIX_WEIGHT_NDIM:
                result[key] = value.unsqueeze(1)
        return result

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, torch.Tensor]:
        return {
            **{
                f"n_gram_embedding.{fqn}": tensor
                for fqn, tensor in self.n_gram_embedding.convert_state_dict_from_hf(
                    {
                        fqn.removeprefix("ple_embedding."): tensor
                        for fqn, tensor in state_dict.items()
                        if fqn.startswith("ple_embedding.")
                    },
                    hf_format=hf_format,
                ).items()
            },
            **{
                f"hidden_states_norm.{fqn.removeprefix('norm_query.')}": tensor.reshape(
                    self.hidden_states_norm.weight.shape
                )
                for fqn, tensor in state_dict.items()
                if fqn == "norm_query.weight"
            },
            **{
                f"key_norm.{fqn.removeprefix('norm_key.')}": tensor.reshape(
                    self.key_norm.weight.shape
                )
                for fqn, tensor in state_dict.items()
                if fqn == "norm_key.weight"
            },
            **{
                f"output_norm.{fqn.removeprefix('norm_conv.')}": tensor.reshape(
                    self.output_norm.weight.shape
                )
                for fqn, tensor in state_dict.items()
                if fqn == "norm_conv.weight"
            },
            **{
                f"key_projection.{fqn.removeprefix('key_proj.')}": tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith("key_proj.")
            },
            **{
                f"value_projection.{fqn.removeprefix('value_proj.')}": tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith("value_proj.")
            },
            **(
                {
                    f"conv.{fqn.removeprefix('conv1d.')}": tensor
                    for fqn, tensor in state_dict.items()
                    if fqn.startswith("conv1d.")
                }
                if not self.disable_conv
                else {}
            ),
        }

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, torch.Tensor]:
        return {
            **{
                f"ple_embedding.{fqn}": tensor
                for fqn, tensor in self.n_gram_embedding.convert_state_dict_to_hf(
                    {
                        fqn.removeprefix("n_gram_embedding."): tensor
                        for fqn, tensor in state_dict.items()
                        if fqn.startswith("n_gram_embedding.")
                    },
                    hf_format=hf_format,
                ).items()
            },
            **{
                f"norm_query.{fqn.removeprefix('hidden_states_norm.')}": tensor.flatten()
                for fqn, tensor in state_dict.items()
                if fqn == "hidden_states_norm.weight"
            },
            **{
                f"norm_key.{fqn.removeprefix('key_norm.')}": tensor.flatten()
                for fqn, tensor in state_dict.items()
                if fqn == "key_norm.weight"
            },
            **{
                f"norm_conv.{fqn.removeprefix('output_norm.')}": tensor.flatten()
                for fqn, tensor in state_dict.items()
                if fqn == "output_norm.weight"
            },
            **{
                f"key_proj.{fqn.removeprefix('key_projection.')}": tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith("key_projection.")
            },
            **{
                f"value_proj.{fqn.removeprefix('value_projection.')}": tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith("value_projection.")
            },
            **(
                {
                    f"conv1d.{fqn.removeprefix('conv.')}": tensor
                    for fqn, tensor in state_dict.items()
                    if fqn.startswith("conv.")
                }
                if not self.disable_conv
                else {}
            ),
        }

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> tuple[str, ...]:
        return (
            *(
                f"ple_embedding.{fqn}"
                for fqn in self.n_gram_embedding.hf_fqns(hf_format=hf_format)
            ),
            *(
                f"norm_query.{fqn}"
                for fqn, _ in get_named_parameters(self.hidden_states_norm)
            ),
            *(f"norm_key.{fqn}" for fqn, _ in get_named_parameters(self.key_norm)),
            *(f"norm_conv.{fqn}" for fqn, _ in get_named_parameters(self.output_norm)),
            *(
                f"key_proj.{fqn}"
                for fqn, _ in get_named_parameters(self.key_projection)
            ),
            *(
                f"value_proj.{fqn}"
                for fqn, _ in get_named_parameters(self.value_projection)
            ),
            *(
                (f"conv1d.{fqn}" for fqn, _ in get_named_parameters(self.conv))
                if not self.disable_conv
                else ()
            ),
        )
