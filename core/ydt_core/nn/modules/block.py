# flake8: noqa: F722
import abc
from collections.abc import Callable, Iterable, Sequence
from typing import Any, ClassVar, Generic, Self, TypeVar, cast

import attrs
import cattrs
import torch
import tyro
from beartype import beartype
from cattrs.strategies import configure_tagged_union
from jaxtyping import Bool, Float, Float32, Int, Int32, Integer
from torch import Tensor
from torch.profiler import record_function

from ydt_core.adapters import (
    ModuleWithCanonicalStateDictAdapter,
    ModuleWithHFStateDictAdapter,
    get_named_parameters,
)
from ydt_core.compile import CompileConfig, CompiledModuleBase
from ydt_core.data.batch import SequenceData
from ydt_core.distributed.activation_checkpointing import ActivationCheckpointingConfig
from ydt_core.distributed.context_parallel import CPModule
from ydt_core.distributed.expert_parallel import EPModule
from ydt_core.experimental.optim.optimizers2d.optimizer2d_module import (
    Optimizer2dModule,
)
from ydt_core.experimental.optim.optimizers2d.param import Optimizer2DParam
from ydt_core.fp8 import Float8Module
from ydt_core.hf_format import HFFormat
from ydt_core.jaxtyping import jaxtyped
from ydt_core.nn import flops
from ydt_core.nn.initialization import WeightInitConfig

from . import ModuleBase, ModuleConfigBase, replace_if_missing
from .attention import (
    AttentionBase,
    AttentionCompileConfig,
    AttentionConfigBase,
    AttentionStateCache,
)
from .attention.gqa import GroupedQueryAttention
from .attention.mask import AttentionMask
from .attention.registry import LINEAR_ATTENTION_CLASSES, AttentionConfigRegistry
from .attention.sparse_attention.attention import SparseAttentionBase
from .feed_forward import (
    FeedForwardBase,
    FeedForwardCompileConfig,
    FeedForwardConfigBase,
)
from .mlp import (
    MLP,
    MLPConfigBase,
    MLPConfigRegistry,
)
from .moe import MoE, MoEConfig
from .moe.router import ZLossConfig
from .n_grams import EngramConfigRegistry
from .n_grams.engram import Engram, EngramCompileConfig
from .norm import NormBase, NormConfigBase, NormConfigRegistry
from .residual import (
    ResidualConfigRegistry,
    ResidualRead,
    ResidualReadInput,
    ResidualWrite,
)
from .residual.gated import GatedResidualConfig
from .residual.mhc import MHCConfig
from .residual.single_pass_mhc import (
    SinglePassMHCConfig,
    SinglePassMHCState,
)
from .residual.single_pass_mhc._common import MHCConfigBase
from .residual.standard import StandardResidualConfig


def fill_norm_defaults[ConfigT: NormConfigBase[NormBase]](
    norm: ConfigT,
    self: "TransformerBlockConfigBase[TransformerBlockBase]",
) -> ConfigT:
    return replace_if_missing(norm, dim=self.dim, bias=self.bias)


def fill_engram_defaults(
    engram: EngramConfigRegistry,
    self: "TransformerBlockConfigBase[TransformerBlockBase]",
) -> EngramConfigRegistry:
    return attrs.evolve(
        replace_if_missing(engram, hidden_size=self.dim),
        initialization=self.initialization,
    )


def fill_attention_defaults[ConfigT: AttentionConfigBase[AttentionBase]](
    attention: ConfigT,
    self: "TransformerBlockConfigBase[TransformerBlockBase]",
) -> ConfigT:
    attention = replace_if_missing(
        attention,
        dim=self.dim,
        bias=self.bias,
        output_bias=self.bias,
    )
    if attention is tyro.constructors.MISSING_NONPROP:
        return attention

    return attrs.evolve(
        attention,
        initialization=attrs.evolve(
            attention.initialization,
            input_std=self.initialization.input_std,
            output_std=self.initialization.output_std,
        ),
    )


def fill_dense_feed_forward_defaults[ConfigT: MLPConfigBase[MLP]](
    feed_forward: ConfigT,
    self: "DenseTransformerBlockConfigBase[DenseTransformerBlock]",
) -> ConfigT:
    feed_forward = replace_if_missing(feed_forward, dim=self.dim, bias=self.bias)
    if feed_forward is tyro.constructors.MISSING_NONPROP:
        return feed_forward

    return attrs.evolve(
        feed_forward,
        initialization=attrs.evolve(
            feed_forward.initialization,
            input_std=self.initialization.input_std,
            output_std=self.initialization.output_std,
        ),
    )


def fill_sparse_feed_forward_defaults[ConfigT: MoEConfig](
    feed_forward: ConfigT,
    self: "SparseTransformerBlockConfigBase[SparseTransformerBlock]",
) -> ConfigT:
    feed_forward = replace_if_missing(
        feed_forward,
        dim=self.dim,
        bias=self.bias,
        num_experts=self.num_experts,
        top_k=self.top_k,
    )
    if feed_forward is tyro.constructors.MISSING_NONPROP:
        return feed_forward

    return attrs.evolve(
        feed_forward,
        initialization=attrs.evolve(
            feed_forward.initialization,
            input_std=self.initialization.input_std,
            output_std=self.initialization.output_std,
        ),
    )


def validate_sparse_feed_forward[ConfigT: MoEConfig](
    config: "SparseTransformerBlockConfigBase[SparseTransformerBlock]",
    _: "attrs.Attribute[ConfigT]",
    feed_forward: ConfigT,
) -> None:
    if (feed_forward.num_experts, feed_forward.top_k) != (
        config.num_experts,
        config.top_k,
    ):
        raise ValueError(
            "Sparse transformer blocks require num_experts and top_k to match "
            "the feed-forward config"
        )


TransformerBlockModuleT_co = TypeVar(
    "TransformerBlockModuleT_co", bound="TransformerBlockBase", covariant=True
)


@attrs.define(slots=False)
class TransformerBlockConfigBase(
    ModuleConfigBase["TransformerBlockBase"],
    Generic[TransformerBlockModuleT_co],  # noqa: UP046
):
    dim: int = tyro.MISSING
    bias: bool = tyro.MISSING
    initialization: WeightInitConfig = attrs.field(
        factory=WeightInitConfig,
        kw_only=True,
    )
    residual: ResidualConfigRegistry = attrs.field(factory=StandardResidualConfig)
    engram: EngramConfigRegistry | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(
            attrs.Converter(fill_engram_defaults, takes_self=True),  # type: ignore[misc, call-overload]
        ),
    )

    pre_attn_norm: NormConfigBase[NormBase] | None = attrs.field(
        kw_only=True,
        converter=attrs.converters.optional(
            attrs.Converter(fill_norm_defaults, takes_self=True)  # type: ignore[misc, call-overload]
        ),
    )
    attention: AttentionConfigBase[AttentionBase] = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_attention_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    pre_ffn_norm: NormConfigBase[NormBase] | None = attrs.field(
        kw_only=True,
        converter=attrs.converters.optional(
            attrs.Converter(fill_norm_defaults, takes_self=True)  # type: ignore[misc, call-overload]
        ),
    )
    feed_forward: FeedForwardConfigBase[FeedForwardBase] = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_dense_feed_forward_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def validate_z_loss_attachment(self, z_loss: ZLossConfig | None) -> None:
        pass

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        engram_active: bool = False,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        """Count one attention, one FFN, and active Engram projections/gate dots.

        The transformer owns residual readers; norms and dropout are omitted.
        """
        total = self.attention.flops_per_batch(
            sequence_lengths, precision=precision
        ) + self.feed_forward.flops_per_batch(sequence_lengths, precision=precision)
        if engram_active:
            if self.engram is None:
                raise ValueError("Selected Engram layers require block.engram")
            total += self.engram.flops_per_batch(sequence_lengths, precision=precision)
        return total

    def recompute_flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        config: ActivationCheckpointingConfig | None = None,
        *,
        engram_active: bool = False,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        if config is None:
            return flops.FlopCount()
        return self.flops_per_batch(
            sequence_lengths, engram_active=engram_active, precision=precision
        ).forward_count()

    @abc.abstractmethod
    def build_module(
        self,
        *,
        block_index: int | None = None,
        engram_index: int | None = None,
    ) -> TransformerBlockModuleT_co: ...

    def validate_engram(self) -> None:
        if self.engram is None:
            raise ValueError("Selected Engram layers require block.engram")
        num_streams = (
            self.residual.num_streams
            if isinstance(self.residual, (MHCConfigBase, GatedResidualConfig))
            else 1
        )
        if (
            self.engram.num_branches != num_streams
            or self.engram.hidden_size != self.dim
        ):
            raise ValueError(
                "Engram branches and hidden size must match the residual streams "
                f"({num_streams} streams of hidden_size={self.dim})"
            )


DenseTransformerBlockModuleT_co = TypeVar(
    "DenseTransformerBlockModuleT_co", bound="DenseTransformerBlock", covariant=True
)


@attrs.define(slots=False)
class DenseTransformerBlockConfigBase(
    TransformerBlockConfigBase[DenseTransformerBlockModuleT_co],
    Generic[DenseTransformerBlockModuleT_co],  # noqa: UP046
):
    residual_dropout: float | None = attrs.field(
        default=None,
        kw_only=True,
        validator=attrs.validators.optional(
            attrs.validators.and_(attrs.validators.gt(0), attrs.validators.lt(1))
        ),
    )
    feed_forward: MLPConfigBase[MLP] = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_dense_feed_forward_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def recompute_flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        config: ActivationCheckpointingConfig | None = None,
        *,
        engram_active: bool = False,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        replay = super().recompute_flops_per_batch(
            sequence_lengths, config, engram_active=engram_active, precision=precision
        )
        if (
            config is not None
            and not self.residual_dropout
            and isinstance(self.residual, StandardResidualConfig)
        ):
            # The residual add saves no tensors. Replay stops at the down projection's inputs.
            replay -= flops.linear(
                sum(sequence_lengths),
                self.feed_forward.hidden_dim,
                self.dim,
                precision=precision,
            ).forward_count()
        return replay


@attrs.define(slots=False)
class DenseTransformerBlockConfig(
    DenseTransformerBlockConfigBase["DenseTransformerBlock"]
):
    type: ClassVar = "Dense"
    pre_attn_norm: NormConfigRegistry | None = attrs.field(
        default=tyro.constructors.MISSING_NONPROP,
        converter=attrs.converters.optional(
            attrs.Converter(fill_norm_defaults, takes_self=True)  # type: ignore[misc, call-overload]
        ),
    )
    attention: AttentionConfigRegistry = attrs.field(
        default=tyro.constructors.MISSING_NONPROP,
        converter=attrs.Converter(fill_attention_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    pre_ffn_norm: NormConfigRegistry | None = attrs.field(
        default=tyro.constructors.MISSING_NONPROP,
        converter=attrs.converters.optional(
            attrs.Converter(fill_norm_defaults, takes_self=True)  # type: ignore[misc, call-overload]
        ),
    )
    feed_forward: MLPConfigRegistry = attrs.field(
        default=tyro.constructors.MISSING_NONPROP,
        converter=attrs.Converter(fill_dense_feed_forward_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def build_module(
        self,
        *,
        block_index: int | None = None,
        engram_index: int | None = None,
    ) -> "DenseTransformerBlock":
        return DenseTransformerBlock(
            self,
            block_index=block_index,
            engram_index=engram_index,
        )


SparseTransformerBlockModuleT_co = TypeVar(
    "SparseTransformerBlockModuleT_co", bound="SparseTransformerBlock", covariant=True
)


@attrs.define(slots=False)
class SparseTransformerBlockConfigBase(
    TransformerBlockConfigBase[SparseTransformerBlockModuleT_co],
    Generic[SparseTransformerBlockModuleT_co],  # noqa: UP046
):
    num_experts: int = tyro.MISSING
    top_k: int = tyro.MISSING
    z_loss: ZLossConfig | None = tyro.constructors.MISSING_NONPROP

    feed_forward: MoEConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_sparse_feed_forward_defaults, takes_self=True),  # type: ignore[misc, call-overload]
        validator=validate_sparse_feed_forward,
    )

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        engram_active: bool = False,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        total = super().flops_per_batch(
            sequence_lengths, engram_active=engram_active, precision=precision
        )
        if self.z_loss is not None:
            total += self.z_loss.flops_per_batch(sequence_lengths, precision=precision)
        return total

    def validate_z_loss_attachment(self, z_loss: ZLossConfig | None) -> None:
        if z_loss is not None and self.z_loss is None:
            raise ValueError(
                "Cannot attach z-loss: the sparse block does not compute it"
            )


@attrs.define(slots=False)
class SparseTransformerBlockConfig(
    SparseTransformerBlockConfigBase["SparseTransformerBlock"]
):
    type: ClassVar = "Sparse"
    pre_attn_norm: NormConfigRegistry | None = attrs.field(
        default=tyro.constructors.MISSING_NONPROP,
        converter=attrs.converters.optional(
            attrs.Converter(fill_norm_defaults, takes_self=True)  # type: ignore[misc, call-overload]
        ),
    )
    attention: AttentionConfigRegistry = attrs.field(
        default=tyro.constructors.MISSING_NONPROP,
        converter=attrs.Converter(fill_attention_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    pre_ffn_norm: NormConfigRegistry | None = attrs.field(
        default=tyro.constructors.MISSING_NONPROP,
        converter=attrs.converters.optional(
            attrs.Converter(fill_norm_defaults, takes_self=True)  # type: ignore[misc, call-overload]
        ),
    )
    feed_forward: MoEConfig = attrs.field(
        default=tyro.constructors.MISSING_NONPROP,
        converter=attrs.Converter(fill_sparse_feed_forward_defaults, takes_self=True),  # type: ignore[misc, call-overload]
        validator=validate_sparse_feed_forward,
    )

    def build_module(
        self,
        *,
        block_index: int | None = None,
        engram_index: int | None = None,
    ) -> "SparseTransformerBlock":
        return SparseTransformerBlock(
            self,
            block_index=block_index,
            engram_index=engram_index,
        )


type TransformerBlockConfig = DenseTransformerBlockConfig | SparseTransformerBlockConfig
configure_tagged_union(
    TransformerBlockConfig,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
)


@attrs.define(slots=False)
class TransformerBlockCompileConfig(CompileConfig):
    residual: CompileConfig | None = None
    engram: EngramCompileConfig | None = None
    pre_attn_norm: CompileConfig | None = None
    attention: AttentionCompileConfig | None = None
    pre_ffn_norm: CompileConfig | None = None
    feed_forward: FeedForwardCompileConfig | None = None


class TransformerBlockBase(
    Float8Module,
    CPModule,
    CompiledModuleBase[TransformerBlockCompileConfig],
    Optimizer2dModule,
    ModuleBase,
    ModuleWithHFStateDictAdapter,
    ModuleWithCanonicalStateDictAdapter,
):
    def __init__(
        self,
        *,
        config: TransformerBlockConfigBase["TransformerBlockBase"],
        block_index: int | None = None,
        engram_index: int | None = None,
    ):
        if block_index is not None and block_index < 0:
            raise ValueError("block index must be non-negative")
        super().__init__()
        self.config = config
        self._attention_residual_hf_prefix = (
            "hc_attn_" if isinstance(config.residual, MHCConfigBase) else "attn_"
        )
        self._ffn_residual_hf_prefix = (
            "hc_ffn_" if isinstance(config.residual, MHCConfigBase) else "mlp_"
        )
        if config.pre_attn_norm is not None:
            self.pre_attn_norm = config.pre_attn_norm.build_module()
        self.attention = config.attention.build_module()
        if config.pre_ffn_norm is not None:
            self.pre_ffn_norm = config.pre_ffn_norm.build_module()
        self.feed_forward = config.feed_forward.build_module()
        self.attention_residual_read: ResidualRead[Any, Any]
        self.attention_residual_write: ResidualWrite[Any, Any]
        self.attention_residual_read, self.attention_residual_write = (
            config.residual.build(
                dim=config.dim,
                index=None if block_index is None else 2 * block_index,
            )
        )
        self.feed_forward_residual_read: ResidualRead[Any, Any]
        self.feed_forward_residual_write: ResidualWrite[Any, Any]
        self.feed_forward_residual_read, self.feed_forward_residual_write = (
            config.residual.build(
                dim=config.dim,
                index=None if block_index is None else 2 * block_index + 1,
            )
        )
        self.engram: Engram | None = None
        if engram_index is not None:
            config.validate_engram()
            if config.engram is None:
                raise ValueError("Selected Engram layers require block.engram")
            self.engram = config.engram.build_module(
                ple_layer_index=engram_index, layer_id=block_index
            )
            self.engram_residual_read: ResidualRead[Any, Any]
            self.engram_residual_write: ResidualWrite[Any, Any]
            self.engram_residual_read, self.engram_residual_write = (
                StandardResidualConfig().build(dim=config.dim, index=block_index)
            )
            self._engram_residual_forward: Callable[
                [Any, Tensor | None, SequenceData], ResidualReadInput
            ]
            if isinstance(config.residual, SinglePassMHCConfig):
                self._engram_residual_forward = self._single_pass_engram_forward
            elif isinstance(config.residual, MHCConfig):
                self._engram_residual_forward = self._mhc_engram_forward
            else:
                self._engram_residual_forward = self._engram_forward

    def _single_pass_engram_forward(
        self,
        read_input: SinglePassMHCState,
        input_ids: Tensor | None,
        sequence_data: SequenceData,
    ) -> SinglePassMHCState:
        streams = self._engram_forward(
            read_input.streams.flatten(-2), input_ids, sequence_data
        ).reshape_as(read_input.streams)
        return SinglePassMHCState(streams, read_input.incoming)

    def _mhc_engram_forward(
        self,
        read_input: Tensor,
        input_ids: Tensor | None,
        sequence_data: SequenceData,
    ) -> Tensor:
        return self._engram_forward(
            read_input.flatten(-2), input_ids, sequence_data
        ).reshape_as(read_input)

    def _engram_forward(
        self,
        x: Tensor,
        input_ids: Tensor | None,
        sequence_data: SequenceData,
    ) -> Tensor:
        assert input_ids is not None, "Engram requires input_ids"
        assert self.engram is not None
        residual_dtype = x.dtype
        # Share the FP32 cast between the gate and identity gradient paths.
        x, write_input = self.engram_residual_read(
            x.to(self.engram.residual_dtype or residual_dtype)
        )
        update = self.engram(x, input_ids, sequence_data)
        return cast("Tensor", self.engram_residual_write(write_input, update)).to(
            residual_dtype
        )

    def warm_up_buffers(self, *, max_position_idx: int | None = None) -> None:
        self.attention.warm_up_buffers(max_position_idx=max_position_idx)

    def _attention_forward(
        self,
        x: Tensor,
        *,
        position_indices: Tensor,
        max_position_idx: int,
        sequence_data: SequenceData,
        attention_mask: AttentionMask | None,
        state_cache: AttentionStateCache | None,
    ) -> Tensor:
        if isinstance(self.attention, GroupedQueryAttention):
            return self.attention(
                x,
                position_indices=position_indices,
                max_position_idx=max_position_idx,
                sequence_data=sequence_data,
                attention_mask=(
                    attention_mask
                    if self.attention.sdpa_impl.requires_attention_mask
                    else None
                ),
                state_cache=state_cache,
            )
        if isinstance(self.attention, SparseAttentionBase):
            sdpa_impl = (
                self.attention.sdpa_impl
                if self.attention.config.sparsity_regime == "dense"
                else self.attention.sparse_sdpa_impl
            )
            return self.attention(
                x,
                position_indices=position_indices,
                max_position_idx=max_position_idx,
                sequence_data=sequence_data,
                attention_mask=(
                    attention_mask if sdpa_impl.requires_attention_mask else None
                ),
                state_cache=state_cache,
            )
        return self.attention(
            x,
            position_indices=position_indices,
            max_position_idx=max_position_idx,
            sequence_data=sequence_data,
            attention_mask=attention_mask,
            state_cache=state_cache,
        )

    def apply_compile(self, config: TransformerBlockCompileConfig) -> Self:
        if config.residual is not None:
            for residual in (
                self.attention_residual_read,
                self.attention_residual_write,
                self.feed_forward_residual_read,
                self.feed_forward_residual_write,
            ):
                residual.apply_compile(config.residual)
        if config.engram is not None and self.engram is not None:
            self.engram.apply_compile(config.engram)
        if config.attention is not None:
            self.attention.apply_compile(config.attention)
        if config.feed_forward is not None:
            self.feed_forward.apply_compile(config.feed_forward)
        if config.pre_attn_norm is not None:
            if self.config.pre_attn_norm is None:
                raise ValueError("Cannot compile an absent pre_attn_norm")
            self.pre_attn_norm.apply_compile(config.pre_attn_norm)
        if config.pre_ffn_norm is not None:
            if self.config.pre_ffn_norm is None:
                raise ValueError("Cannot compile an absent pre_ffn_norm")
            self.pre_ffn_norm.apply_compile(config.pre_ffn_norm)
        super().apply_compile(config)
        return self

    def transform_2d(
        self, state_dict: dict[str, Tensor]
    ) -> dict[str, Optimizer2DParam]:
        return {
            **(
                {
                    f"engram.{key}": value
                    for key, value in self.engram.transform_2d(
                        {
                            key.removeprefix("engram."): value
                            for key, value in state_dict.items()
                            if key.startswith("engram.")
                        }
                    ).items()
                }
                if self.engram is not None
                else {}
            ),
            **{
                f"attention.{key}": value
                for key, value in self.attention.transform_2d(
                    {
                        key.removeprefix("attention."): value
                        for key, value in state_dict.items()
                        if key.startswith("attention.")
                    }
                ).items()
            },
            **{
                f"feed_forward.{key}": value
                for key, value in self.feed_forward.transform_2d(
                    {
                        key.removeprefix("feed_forward."): value
                        for key, value in state_dict.items()
                        if key.startswith("feed_forward.")
                    }
                ).items()
            },
        }

    def reverse_transform_2d(self, state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
        return {
            **(
                {
                    f"engram.{key}": value
                    for key, value in self.engram.reverse_transform_2d(
                        {
                            key.removeprefix("engram."): value
                            for key, value in state_dict.items()
                            if key.startswith("engram.")
                        }
                    ).items()
                }
                if self.engram is not None
                else {}
            ),
            **{
                f"attention.{key}": value
                for key, value in self.attention.reverse_transform_2d(
                    {
                        key.removeprefix("attention."): value
                        for key, value in state_dict.items()
                        if key.startswith("attention.")
                    }
                ).items()
            },
            **{
                f"feed_forward.{key}": value
                for key, value in self.feed_forward.reverse_transform_2d(
                    {
                        key.removeprefix("feed_forward."): value
                        for key, value in state_dict.items()
                        if key.startswith("feed_forward.")
                    }
                ).items()
            },
        }

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {
            **(
                {
                    f"engram.{key}": value
                    for key, value in self.engram.convert_state_dict_from_hf(
                        {
                            key.removeprefix(self.engram.hf_prefix): value
                            for key, value in state_dict.items()
                            if key.startswith(self.engram.hf_prefix)
                        },
                        hf_format=hf_format,
                    ).items()
                }
                if self.engram is not None
                else {}
            ),
            **(
                {
                    f"pre_attn_norm.{key.removeprefix('input_layernorm.')}": value
                    for key, value in state_dict.items()
                    if (key.startswith("input_layernorm."))
                }
                if self.config.pre_attn_norm is not None
                else {}
            ),
            **{
                f"attention.{key}": value
                for key, value in self.attention.convert_state_dict_from_hf(
                    {
                        key.removeprefix("self_attn.").removeprefix(
                            "linear_attn."
                        ): value
                        for key, value in state_dict.items()
                        if key.startswith("self_attn.")
                        or key.startswith("linear_attn.")
                    },
                    hf_format=hf_format,
                ).items()
            },
            **(
                {
                    f"pre_ffn_norm.{key.removeprefix('post_attention_layernorm.')}": value
                    for key, value in state_dict.items()
                    if key.startswith("post_attention_layernorm.")
                }
                if self.config.pre_ffn_norm is not None
                else {}
            ),
            **{
                f"feed_forward.{key}": value
                for key, value in self.feed_forward.convert_state_dict_from_hf(
                    {
                        key.removeprefix("mlp."): value
                        for key, value in state_dict.items()
                        if key.startswith("mlp.")
                    },
                    hf_format=hf_format,
                ).items()
            },
            **{
                f"attention_residual_read.{key}": value
                for key, value in self.attention_residual_read.convert_state_dict_from_hf(
                    {
                        key.removeprefix(self._attention_residual_hf_prefix): value
                        for key, value in state_dict.items()
                        if key.startswith(self._attention_residual_hf_prefix)
                    },
                    hf_format=hf_format,
                ).items()
            },
            **{
                f"attention_residual_write.{key}": value
                for key, value in self.attention_residual_write.convert_state_dict_from_hf(
                    {
                        key.removeprefix(self._attention_residual_hf_prefix): value
                        for key, value in state_dict.items()
                        if key.startswith(self._attention_residual_hf_prefix)
                    },
                    hf_format=hf_format,
                ).items()
            },
            **{
                f"feed_forward_residual_read.{key}": value
                for key, value in self.feed_forward_residual_read.convert_state_dict_from_hf(
                    {
                        key.removeprefix(self._ffn_residual_hf_prefix): value
                        for key, value in state_dict.items()
                        if key.startswith(self._ffn_residual_hf_prefix)
                    },
                    hf_format=hf_format,
                ).items()
            },
            **{
                f"feed_forward_residual_write.{key}": value
                for key, value in self.feed_forward_residual_write.convert_state_dict_from_hf(
                    {
                        key.removeprefix(self._ffn_residual_hf_prefix): value
                        for key, value in state_dict.items()
                        if key.startswith(self._ffn_residual_hf_prefix)
                    },
                    hf_format=hf_format,
                ).items()
            },
        }

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {
            **(
                {
                    f"{self.engram.hf_prefix}{key}": value
                    for key, value in self.engram.convert_state_dict_to_hf(
                        {
                            key.removeprefix("engram."): value
                            for key, value in state_dict.items()
                            if key.startswith("engram.")
                        },
                        hf_format=hf_format,
                    ).items()
                }
                if self.engram is not None
                else {}
            ),
            **(
                {
                    f"input_layernorm.{key.removeprefix('pre_attn_norm.')}": value
                    for key, value in state_dict.items()
                    if key.startswith("pre_attn_norm.")
                }
                if self.config.pre_attn_norm is not None
                else {}
            ),
            **{
                (
                    f"linear_attn.{key}"
                    if isinstance(self.attention, LINEAR_ATTENTION_CLASSES)
                    else f"self_attn.{key}"
                ): value
                for key, value in self.attention.convert_state_dict_to_hf(
                    {
                        key.removeprefix("attention."): value
                        for key, value in state_dict.items()
                        if key.startswith("attention.")
                    },
                    hf_format=hf_format,
                ).items()
            },
            **(
                {
                    f"post_attention_layernorm.{key.removeprefix('pre_ffn_norm.')}": value
                    for key, value in state_dict.items()
                    if key.startswith("pre_ffn_norm.")
                }
                if self.config.pre_ffn_norm is not None
                else {}
            ),
            **{
                f"mlp.{key}": value
                for key, value in self.feed_forward.convert_state_dict_to_hf(
                    {
                        key.removeprefix("feed_forward."): value
                        for key, value in state_dict.items()
                        if key.startswith("feed_forward.")
                    },
                    hf_format=hf_format,
                ).items()
            },
            **{
                f"{self._attention_residual_hf_prefix}{key}": value
                for key, value in self.attention_residual_read.convert_state_dict_to_hf(
                    {
                        key.removeprefix("attention_residual_read."): value
                        for key, value in state_dict.items()
                        if key.startswith("attention_residual_read.")
                    },
                    hf_format=hf_format,
                ).items()
            },
            **{
                f"{self._attention_residual_hf_prefix}{key}": value
                for key, value in self.attention_residual_write.convert_state_dict_to_hf(
                    {
                        key.removeprefix("attention_residual_write."): value
                        for key, value in state_dict.items()
                        if key.startswith("attention_residual_write.")
                    },
                    hf_format=hf_format,
                ).items()
            },
            **{
                f"{self._ffn_residual_hf_prefix}{key}": value
                for key, value in self.feed_forward_residual_read.convert_state_dict_to_hf(
                    {
                        key.removeprefix("feed_forward_residual_read."): value
                        for key, value in state_dict.items()
                        if key.startswith("feed_forward_residual_read.")
                    },
                    hf_format=hf_format,
                ).items()
            },
            **{
                f"{self._ffn_residual_hf_prefix}{key}": value
                for key, value in self.feed_forward_residual_write.convert_state_dict_to_hf(
                    {
                        key.removeprefix("feed_forward_residual_write."): value
                        for key, value in state_dict.items()
                        if key.startswith("feed_forward_residual_write.")
                    },
                    hf_format=hf_format,
                ).items()
            },
        }

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> Iterable[str]:
        return (
            *(
                (
                    f"{self.engram.hf_prefix}{fqn}"
                    for fqn in self.engram.hf_fqn_to_shard_dim_mapping(
                        hf_format=hf_format
                    )
                )
                if self.engram is not None
                else ()
            ),
            *(
                (
                    f"input_layernorm.{fqn}"
                    for fqn, _ in get_named_parameters(self.pre_attn_norm)
                )
                if self.config.pre_attn_norm is not None
                else ()
            ),
            *(
                (
                    f"linear_attn.{fqn}"
                    if isinstance(self.attention, LINEAR_ATTENTION_CLASSES)
                    else f"self_attn.{fqn}"
                )
                for fqn in self.attention.hf_fqns(hf_format=hf_format)
            ),
            *(
                (
                    f"post_attention_layernorm.{fqn}"
                    for fqn, _ in get_named_parameters(self.pre_ffn_norm)
                )
                if self.config.pre_ffn_norm is not None
                else ()
            ),
            *(f"mlp.{fqn}" for fqn in self.feed_forward.hf_fqns(hf_format=hf_format)),
            *(
                f"{self._attention_residual_hf_prefix}{fqn}"
                for fqn in self.attention_residual_read.hf_fqns(hf_format=hf_format)
            ),
            *(
                f"{self._attention_residual_hf_prefix}{fqn}"
                for fqn in self.attention_residual_write.hf_fqns(hf_format=hf_format)
            ),
            *(
                f"{self._ffn_residual_hf_prefix}{fqn}"
                for fqn in self.feed_forward_residual_read.hf_fqns(hf_format=hf_format)
            ),
            *(
                f"{self._ffn_residual_hf_prefix}{fqn}"
                for fqn in self.feed_forward_residual_write.hf_fqns(hf_format=hf_format)
            ),
        )

    def hf_fqn_to_shard_dim_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        return {
            **(
                {
                    f"{self.engram.hf_prefix}{fqn}": dim
                    for fqn, dim in self.engram.hf_fqn_to_shard_dim_mapping(
                        hf_format=hf_format
                    ).items()
                }
                if self.engram is not None
                else {}
            ),
            **(
                {
                    f"input_layernorm.{fqn}": 0
                    for fqn, _ in get_named_parameters(self.pre_attn_norm)
                }
                if self.config.pre_attn_norm is not None
                else {}
            ),
            **{
                (
                    f"linear_attn.{fqn}"
                    if isinstance(self.attention, LINEAR_ATTENTION_CLASSES)
                    else f"self_attn.{fqn}"
                ): dim
                for fqn, dim in self.attention.hf_fqn_to_shard_dim_mapping(
                    hf_format=hf_format,
                ).items()
            },
            **(
                {
                    f"post_attention_layernorm.{fqn}": 0
                    for fqn, _ in get_named_parameters(self.pre_ffn_norm)
                }
                if self.config.pre_ffn_norm is not None
                else {}
            ),
            **{
                f"mlp.{fqn}": dim
                for fqn, dim in self.feed_forward.hf_fqn_to_shard_dim_mapping(
                    hf_format=hf_format,
                ).items()
            },
            **{
                f"{self._attention_residual_hf_prefix}{fqn}": dim
                for fqn, dim in self.attention_residual_read.hf_fqn_to_shard_dim_mapping(
                    hf_format=hf_format,
                ).items()
            },
            **{
                f"{self._attention_residual_hf_prefix}{fqn}": dim
                for fqn, dim in self.attention_residual_write.hf_fqn_to_shard_dim_mapping(
                    hf_format=hf_format,
                ).items()
            },
            **{
                f"{self._ffn_residual_hf_prefix}{fqn}": dim
                for fqn, dim in self.feed_forward_residual_read.hf_fqn_to_shard_dim_mapping(
                    hf_format=hf_format,
                ).items()
            },
            **{
                f"{self._ffn_residual_hf_prefix}{fqn}": dim
                for fqn, dim in self.feed_forward_residual_write.hf_fqn_to_shard_dim_mapping(
                    hf_format=hf_format,
                ).items()
            },
        }


class DenseTransformerBlock(TransformerBlockBase):
    config: DenseTransformerBlockConfigBase[Self]

    def __init__(
        self,
        config: DenseTransformerBlockConfigBase[Self],
        *,
        block_index: int | None = None,
        engram_index: int | None = None,
    ):
        super().__init__(
            config=config,
            block_index=block_index,
            engram_index=engram_index,
        )
        if config.residual_dropout:
            self.residual_dropout = torch.nn.Dropout(config.residual_dropout)

    feed_forward: MLP

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        read_input: ResidualReadInput,
        /,
        *,
        input_ids: Int[Tensor, " t"] | None = None,
        position_indices: (
            Int[torch.Tensor, " t"]
            | Int[torch.Tensor, "t 2"]
            | Int[torch.Tensor, "t 3"]
        ),
        max_position_idx: int,
        sequence_data: SequenceData,
        attention_mask: AttentionMask | None = None,
        padding_mask: Bool[torch.Tensor, " t"] | None = None,
        loss_scale_factor: float | Float[torch.Tensor, ""] | None = None,
        state_cache: AttentionStateCache | None = None,
    ) -> ResidualReadInput:
        if self.engram is not None:
            with record_function("engram"), self.create_timer("engram"):
                read_input = self._engram_residual_forward(
                    read_input, input_ids, sequence_data
                )
        with record_function("attention"), self.create_timer("attention"):
            x, write_input = self.attention_residual_read(read_input)
            if self.config.pre_attn_norm is not None:
                x = cast("torch.Tensor", self.pre_attn_norm(x))
            x = self._attention_forward(
                x,
                position_indices=position_indices,
                max_position_idx=max_position_idx,
                sequence_data=sequence_data,
                attention_mask=attention_mask,
                state_cache=state_cache,
            )
            if self.config.residual_dropout:
                x = self.residual_dropout(x)
            read_input = self.attention_residual_write(write_input, x)
        with record_function("feed_forward"), self.create_timer("feed_forward"):
            x, write_input = self.feed_forward_residual_read(read_input)
            if self.config.pre_ffn_norm is not None:
                x = cast("torch.Tensor", self.pre_ffn_norm(x))
            x = self.feed_forward(x, padding_mask=padding_mask)
            if self.config.residual_dropout:
                x = self.residual_dropout(x)
            read_input = self.feed_forward_residual_write(write_input, x)
        return read_input


class SparseTransformerBlock(EPModule, TransformerBlockBase):
    config: SparseTransformerBlockConfigBase[Self]

    def __init__(
        self,
        config: SparseTransformerBlockConfigBase[Self],
        *,
        block_index: int | None = None,
        engram_index: int | None = None,
    ):
        super().__init__(
            config=config,
            block_index=block_index,
            engram_index=engram_index,
        )
        if config.z_loss is not None:
            self.z_loss = config.z_loss.build_module()

    feed_forward: MoE

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        read_input: ResidualReadInput,
        /,
        *,
        input_ids: Int[Tensor, " t"] | None = None,
        position_indices: (
            Int[torch.Tensor, " t"]
            | Int[torch.Tensor, "t 2"]
            | Int[torch.Tensor, "t 3"]
        ),
        max_position_idx: int,
        sequence_data: SequenceData,
        attention_mask: AttentionMask | None = None,
        padding_mask: Bool[torch.Tensor, " t"] | None = None,
        loss_scale_factor: float | Float[torch.Tensor, ""] | None = None,
        state_cache: AttentionStateCache | None = None,
        routed_expert_ids: Integer[torch.Tensor, "t {self.config.top_k}"] | None = None,
        replay_token_mask: Bool[torch.Tensor, " t"] | None = None,
    ) -> tuple[
        ResidualReadInput,
        Float32[torch.Tensor, " {self.config.num_experts}"],
        Int32[torch.Tensor, " {self.config.num_experts}"],
        Float[torch.Tensor, ""] | None,
    ]:
        z_loss: torch.Tensor | None = None
        if self.engram is not None:
            with record_function("engram"), self.create_timer("engram"):
                read_input = self._engram_residual_forward(
                    read_input, input_ids, sequence_data
                )
        with record_function("attention"), self.create_timer("attention"):
            x, write_input = self.attention_residual_read(read_input)
            if self.config.pre_attn_norm is not None:
                x = cast("torch.Tensor", self.pre_attn_norm(x))
            x = self._attention_forward(
                x,
                position_indices=position_indices,
                max_position_idx=max_position_idx,
                sequence_data=sequence_data,
                attention_mask=attention_mask,
                state_cache=state_cache,
            )
            read_input = self.attention_residual_write(write_input, x)
        with record_function("feed_forward"), self.create_timer("feed_forward"):
            x, write_input = self.feed_forward_residual_read(read_input)
            if self.config.pre_ffn_norm is not None:
                x = cast("torch.Tensor", self.pre_ffn_norm(x))
            x, expert_score_sums, num_tokens_per_expert = self.feed_forward(
                x,
                padding_mask=padding_mask,
                routed_expert_ids=routed_expert_ids,
                replay_token_mask=replay_token_mask,
            )
            if self.config.z_loss is not None and torch.is_grad_enabled():
                z_loss = self.z_loss(
                    x,
                    padding_mask=padding_mask,
                    scale_factor=loss_scale_factor,
                )
            read_input = self.feed_forward_residual_write(write_input, x)
        return (
            read_input,
            expert_score_sums,
            num_tokens_per_expert,
            z_loss,
        )
