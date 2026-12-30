# flake8: noqa: F722
import abc
import copy
from collections.abc import ItemsView, Iterable, Sequence, ValuesView
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Generic,
    Self,
    TypeVar,
    cast,
    overload,
)

import attrs
import cattrs
import torch
import torch.nn as nn
import tyro
from beartype import beartype
from cattrs.strategies import configure_tagged_union
from jaxtyping import Bool, Float, Int, Integer
from torch import Tensor
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
)
from torch.distributed.tensor import Shard

from ydt_core.adapters import (
    ModuleWithCanonicalStateDictAdapter,
    ModuleWithHFStateDictAdapter,
    get_named_parameters,
)
from ydt_core.compile import CompileConfig, CompiledModuleBase
from ydt_core.data.batch import SequenceData
from ydt_core.distributed.activation_checkpointing import (
    ActivationCheckpointingConfig,
    unwrap_module,
)
from ydt_core.distributed.context_parallel import CPModule
from ydt_core.distributed.expert_parallel import EPModule
from ydt_core.distributed.fsdp import (
    DPCPModule,
    FSDP2Config,
    FSDPConfig,
)
from ydt_core.distributed.parallel_dims import ParallelDims
from ydt_core.experimental.distributed.pipeline_parallel.common import (
    ATTACH_Z_LOSSES_TAG,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_func_factory,
)
from ydt_core.experimental.optim.optimizers2d.optimizer2d_module import (
    Optimizer2dModule,
)
from ydt_core.experimental.optim.optimizers2d.param import Optimizer2DParam
from ydt_core.fp8 import Float8Module
from ydt_core.hf_format import HFFormat
from ydt_core.jaxtyping import jaxtyped
from ydt_core.logging.metrics.metric import ReduceOp, TransformOp
from ydt_core.nn import flops
from ydt_core.nn.initialization import BASE_INIT_STD, output_init_std

from . import ModuleBase, ModuleConfigBase, replace_if_missing
from .attention._base import AttentionStateCache
from .attention.gqa import GroupedQueryAttention, GroupedQueryAttentionConfigBase
from .attention.mask import AttentionMask, AttentionMaskConfigBase
from .block import (
    DenseTransformerBlock,
    DenseTransformerBlockConfigBase,
    SparseTransformerBlock,
    SparseTransformerBlockConfigBase,
    TransformerBlockBase,
    TransformerBlockCompileConfig,
    TransformerBlockConfig,
    TransformerBlockConfigBase,
)
from .embedding import EmbeddingConfig
from .moe.router import (
    LoadBalancingLossConfig,
    ZLossConfig,
    attach_auxiliary_loss,
)
from .n_grams.ngram_embedding import NgramEmbeddingBase
from .norm import (
    NormBase,
    NormConfigBase,
    NormConfigRegistry,
)
from .residual import (
    FinalResidualRead,
    ResidualConfigRegistry,
    ResidualReadInput,
)
from .residual.attention import AttentionResidualConfig
from .residual.gated import GatedResidualConfig
from .residual.single_pass_mhc._common import MHCConfigBase
from .residual.standard import (
    StandardResidualConfig,
)

if TYPE_CHECKING:
    from ydt_core.logging.metrics.timers import TimerRecord


def fill_tok_embeddings_defaults[ConfigT: EmbeddingConfig](
    tok_embeddings: ConfigT,
    self: "TransformerConfigBase[Transformer]",
) -> ConfigT:
    tok_embeddings = replace_if_missing(
        tok_embeddings, num_embeddings=self.num_token_embeddings, embedding_dim=self.dim
    )
    if tok_embeddings is tyro.constructors.MISSING_NONPROP:
        return tok_embeddings
    return attrs.evolve(
        tok_embeddings,
        initialization=attrs.evolve(
            tok_embeddings.initialization, input_std=self.base_init_std
        ),
    )


def fill_norm_defaults[ConfigT: NormConfigBase[NormBase]](
    norm: ConfigT,
    self: "TransformerConfigBase[Transformer]",
) -> ConfigT:
    return replace_if_missing(norm, dim=self.dim, bias=self.bias)


TransformerModuleT_co = TypeVar(
    "TransformerModuleT_co", bound="Transformer", covariant=True
)

type _AttentionMaskSpec = tuple[AttentionMaskConfigBase, bool]


def _block_attention_mask_spec(
    block: TransformerBlockConfigBase[TransformerBlockBase],
) -> _AttentionMaskSpec | None:
    attention = block.attention
    if not isinstance(attention, GroupedQueryAttentionConfigBase):
        return None
    return (attention.attention_mask_config, attention.causal)


@pp_func_factory("GPU", op_name=ATTACH_Z_LOSSES_TAG)
def attach_z_losses(x: torch.Tensor, z_losses: list[torch.Tensor]) -> torch.Tensor:
    return attach_auxiliary_loss(x, torch.stack(z_losses).mean())


def validate_load_balancing_loss(
    config: "TransformerConfigBase[Transformer]",
    _: "attrs.Attribute[LoadBalancingLossConfig | None]",
    load_balancing_loss: LoadBalancingLossConfig | None,
) -> None:
    if load_balancing_loss is not None and not config.has_sparse_blocks():
        raise ValueError("Load-balancing loss requires at least one sparse block")


def validate_z_loss(
    config: "TransformerConfigBase[Transformer]",
    _: "attrs.Attribute[ZLossConfig | None]",
    z_loss: ZLossConfig | None,
) -> None:
    if z_loss is not None and not config.has_sparse_blocks():
        raise ValueError("Z-loss requires at least one sparse block")


def validate_engram_layers(
    config: "TransformerConfigBase[Transformer]",
    _: "attrs.Attribute[list[int]]",
    layers: list[int],
) -> None:
    for idx in layers:
        if idx < 0 or idx >= config.num_layers:
            raise ValueError(
                f"Invalid layer index {idx} in engram_layers. "
                f"Must be in range [0, {config.num_layers})."
            )
        config.blocks[idx].validate_engram()
        if isinstance(config.blocks[idx].residual, AttentionResidualConfig):
            raise ValueError(
                "Engram requires a tensor residual state and cannot be combined with AttnRes"
            )


def validate_residual(
    config: "TransformerConfigBase[Transformer]",
    _: "attrs.Attribute[ResidualConfigRegistry]",
    residual: ResidualConfigRegistry,
) -> None:
    if isinstance(residual, GatedResidualConfig):
        if config.norm is not None or any(
            block.pre_attn_norm is not None or block.pre_ffn_norm is not None
            for block in config.blocks
        ):
            raise ValueError(
                "Gated residuals apply normalization internally. "
                "Set transformer.norm, block.pre_attn_norm, and block.pre_ffn_norm to None."
            )
    elif config.norm is None:
        raise ValueError(
            "Standard, AttnRes, MHC, and SinglePassMHC residuals require a final normalization layer. "
            "Set transformer.norm to a norm config instead of None."
        )
    if isinstance(residual, MHCConfigBase) and any(
        block.pre_attn_norm is None or block.pre_ffn_norm is None
        for block in config.blocks
    ):
        raise ValueError(
            f"{residual.type} requires ordinary attention and FFN pre-normalization"
        )


@attrs.define(slots=False)
class TransformerConfigBase(
    ModuleConfigBase[TransformerModuleT_co],
    Generic[TransformerModuleT_co],  # noqa: UP046
):
    """Config for a transformer module."""

    dim: int = tyro.MISSING
    bias: bool = tyro.MISSING
    base_init_std: float = BASE_INIT_STD
    num_token_embeddings: int = tyro.MISSING

    tok_embeddings: EmbeddingConfig = attrs.field(
        factory=EmbeddingConfig,
        converter=attrs.Converter(fill_tok_embeddings_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    num_layers: int = tyro.MISSING
    engram_layers: list[int] = attrs.field(
        factory=list,
        validator=validate_engram_layers,
    )
    norm: NormConfigBase[NormBase] | None = attrs.field(
        default=tyro.constructors.MISSING_NONPROP,
        converter=attrs.converters.optional(
            attrs.Converter(fill_norm_defaults, takes_self=True)  # type: ignore[misc, call-overload]
        ),
    )
    load_balancing_loss: LoadBalancingLossConfig | None = attrs.field(
        default=None,
        validator=validate_load_balancing_loss,
    )
    z_loss: ZLossConfig | None = attrs.field(
        default=None,
        validator=validate_z_loss,
    )
    residual: ResidualConfigRegistry = attrs.field(
        factory=StandardResidualConfig,
        validator=validate_residual,
    )

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        """Sum blocks, active Engram branches and all residual readers.

        Count AttnRes history/final read globally. Norms and embedding lookups
        have zero contraction costs.
        """
        rows = sum(sequence_lengths)
        if not rows:
            return flops.FlopCount()
        blocks = self._blocks_for_flops()
        total = self.tok_embeddings.flops_per_batch(
            sequence_lengths, precision=precision
        )
        costs: dict[tuple[int, bool], flops.FlopCount] = {}
        engram_layers = set(self.engram_layers)
        for index, block in enumerate(blocks):
            engram_active = index in engram_layers
            key = id(block), engram_active
            if key not in costs:
                costs[key] = block.flops_per_batch(
                    sequence_lengths, engram_active=engram_active, precision=precision
                )
            total += costs[key]
        total += self.residual.flops_per_batch(
            sequence_lengths,
            dim=self.dim,
            num_sublayers=2 * len(blocks),
            precision=precision,
        )
        if self.norm is not None:
            total += self.norm.flops_per_batch(sequence_lengths, precision=precision)
        return total

    def recompute_flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        config: ActivationCheckpointingConfig | None = None,
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        """Replay forwards in the first L-skip_last_n_blocks blocks.

        Include active Engram/residual reads, excluding final readers and adjoints.
        AttnRes uses actual source history; replay adds no canonical MFU FLOPs.
        """
        if config is None:
            return flops.FlopCount()
        blocks = self._blocks_for_flops()
        num_checkpointed = len(blocks) - config.skip_last_n_blocks
        if num_checkpointed < 0:
            raise ValueError(
                f"skip_last_n_blocks={config.skip_last_n_blocks} exceeds {len(blocks)} transformer layers."
            )
        rows = sum(sequence_lengths)
        if not num_checkpointed or not rows:
            return flops.FlopCount()
        total = flops.FlopCount()
        costs: dict[tuple[int, bool], flops.FlopCount] = {}
        engram_layers = set(self.engram_layers)
        for index, block in enumerate(blocks[:num_checkpointed]):
            engram_active = index in engram_layers
            key = id(block), engram_active
            if key not in costs:
                costs[key] = block.recompute_flops_per_batch(
                    sequence_lengths,
                    config,
                    engram_active=engram_active,
                    precision=precision,
                )
            total += costs[key]
        total += self.residual.flops_per_batch(
            sequence_lengths,
            dim=self.dim,
            num_sublayers=2 * num_checkpointed,
            include_final_read=False,
            precision=precision,
        ).forward_count()
        return total

    def _blocks_for_flops(
        self,
    ) -> Sequence[TransformerBlockConfigBase[TransformerBlockBase]]:
        """Read-only templates for counting; construction still uses independent blocks."""
        return self.blocks

    @property
    @abc.abstractmethod
    def blocks(
        self,
    ) -> Sequence[TransformerBlockConfigBase[TransformerBlockBase]]: ...

    @property
    @abc.abstractmethod
    def attention_mask_spec(self) -> _AttentionMaskSpec | None: ...

    def has_sparse_blocks(self) -> bool:
        return any(
            isinstance(block, SparseTransformerBlockConfigBase) for block in self.blocks
        )


def fill_block_defaults[ConfigT: TransformerBlockConfigBase[TransformerBlockBase]](
    block: ConfigT,
    self: "TransformerConfigBase[Transformer]",
) -> ConfigT:
    block = replace_if_missing(
        block,
        dim=self.dim,
        bias=self.bias,
        z_loss=self.z_loss,
    )
    if block is tyro.constructors.MISSING_NONPROP:
        return block

    return attrs.evolve(
        block,
        residual=self.residual,
        engram=(
            replace_if_missing(block.engram, vocab_size=self.num_token_embeddings)
            if block.engram is not None
            else None
        ),
        initialization=attrs.evolve(
            block.initialization,
            input_std=self.base_init_std,
            output_std=output_init_std(self.num_layers, base_std=self.base_init_std),
        ),
    )


def fill_dense_block_defaults[
    ConfigT: DenseTransformerBlockConfigBase[DenseTransformerBlock]
](
    block: ConfigT,
    self: "TransformerConfigBase[Transformer]",
) -> ConfigT:
    block = replace_if_missing(
        block,
        dim=self.dim,
        bias=self.bias,
    )
    if block is tyro.constructors.MISSING_NONPROP:
        return block

    if not isinstance(self, TransformerConfigBase):
        return block

    return attrs.evolve(
        block,
        residual=self.residual,
        engram=(
            replace_if_missing(block.engram, vocab_size=self.num_token_embeddings)
            if block.engram is not None
            else None
        ),
        initialization=attrs.evolve(
            block.initialization,
            input_std=self.base_init_std,
            output_std=output_init_std(self.num_layers, base_std=self.base_init_std),
        ),
    )


def fill_sparse_block_defaults[
    ConfigT: SparseTransformerBlockConfigBase[SparseTransformerBlock]
](
    block: ConfigT,
    self: "TransformerConfigBase[Transformer]",
) -> ConfigT:
    block = replace_if_missing(
        block,
        dim=self.dim,
        bias=self.bias,
        z_loss=self.z_loss,
    )
    if block is tyro.constructors.MISSING_NONPROP:
        return block

    return attrs.evolve(
        block,
        residual=self.residual,
        engram=(
            replace_if_missing(block.engram, vocab_size=self.num_token_embeddings)
            if block.engram is not None
            else None
        ),
        initialization=attrs.evolve(
            block.initialization,
            input_std=self.base_init_std,
            output_std=output_init_std(self.num_layers, base_std=self.base_init_std),
        ),
    )


TransformerBlockConfigT_co = TypeVar(
    "TransformerBlockConfigT_co",
    bound="TransformerBlockConfigBase[TransformerBlockBase]",
    covariant=True,
)


@attrs.define(slots=False)
class UniformBlockTransformerConfigBase(
    TransformerConfigBase[TransformerModuleT_co],
    Generic[TransformerBlockConfigT_co, TransformerModuleT_co],  # noqa: UP046
):
    block: TransformerBlockConfigT_co = attrs.field(kw_only=True)

    def _blocks_for_flops(self) -> Sequence[TransformerBlockConfigT_co]:
        return (self.block,) * self.num_layers

    @property
    def blocks(self) -> Sequence[TransformerBlockConfigT_co]:
        return [copy.deepcopy(self.block) for _ in range(self.num_layers)]

    @property
    def attention_mask_spec(self) -> _AttentionMaskSpec | None:
        return _block_attention_mask_spec(self.block)


@attrs.define(slots=False)
class UniformBlockTransformerConfig(
    UniformBlockTransformerConfigBase[TransformerBlockConfig, "Transformer"]
):
    type: ClassVar = "Uniform"

    block: TransformerBlockConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    norm: NormConfigRegistry | None = attrs.field(
        default=tyro.constructors.MISSING_NONPROP,
        converter=attrs.converters.optional(
            attrs.Converter(fill_norm_defaults, takes_self=True)  # type: ignore[misc, call-overload]
        ),
    )

    def build_module(self) -> "Transformer":
        return Transformer(self)


FullAttentionBlockConfigT_co = TypeVar(
    "FullAttentionBlockConfigT_co",
    bound="TransformerBlockConfigBase[TransformerBlockBase]",
    covariant=True,
)

LinearAttentionBlockConfigT_co = TypeVar(
    "LinearAttentionBlockConfigT_co",
    bound="TransformerBlockConfigBase[TransformerBlockBase]",
    covariant=True,
)


@attrs.define(slots=False)
class HybridBlockTransformerConfigBase(
    TransformerConfigBase[TransformerModuleT_co],
    Generic[  # noqa: UP046
        FullAttentionBlockConfigT_co,
        LinearAttentionBlockConfigT_co,
        TransformerModuleT_co,
    ],
):
    full_attention_block: FullAttentionBlockConfigT_co = attrs.field(kw_only=True)
    linear_attention_block: LinearAttentionBlockConfigT_co = attrs.field(kw_only=True)
    full_attention_layers: list[int] = attrs.field(factory=list)

    def _blocks_for_flops(
        self,
    ) -> Sequence[FullAttentionBlockConfigT_co | LinearAttentionBlockConfigT_co]:
        return tuple(
            self.full_attention_block
            if i in self.full_attention_layers
            else self.linear_attention_block
            for i in range(self.num_layers)
        )

    @property
    def blocks(
        self,
    ) -> Sequence[FullAttentionBlockConfigT_co | LinearAttentionBlockConfigT_co]:
        return [
            copy.deepcopy(
                self.full_attention_block
                if i in self.full_attention_layers
                else self.linear_attention_block
            )
            for i in range(self.num_layers)
        ]

    @property
    def attention_mask_spec(self) -> _AttentionMaskSpec | None:
        if not self.full_attention_layers:
            return None
        return _block_attention_mask_spec(self.full_attention_block)

    def __attrs_post_init__(self) -> None:
        """Validate that all full_attention_layers indices are valid."""
        for idx in self.full_attention_layers:
            if idx < 0 or idx >= self.num_layers:
                raise ValueError(
                    f"Invalid layer index {idx} in full_attention_layers. "
                    f"Must be in range [0, {self.num_layers})."
                )


@attrs.define(slots=False)
class HybridBlockTransformerConfig(
    HybridBlockTransformerConfigBase[
        TransformerBlockConfig, TransformerBlockConfig, "Transformer"
    ]
):
    type: ClassVar = "Hybrid"
    full_attention_block: TransformerBlockConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    linear_attention_block: TransformerBlockConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    norm: NormConfigRegistry | None = attrs.field(
        default=tyro.constructors.MISSING_NONPROP,
        converter=attrs.converters.optional(
            attrs.Converter(fill_norm_defaults, takes_self=True)  # type: ignore[misc, call-overload]
        ),
    )

    def build_module(self) -> "Transformer":
        return Transformer(self)


type TransformerConfig = UniformBlockTransformerConfig | HybridBlockTransformerConfig

configure_tagged_union(
    TransformerConfig,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
)


@attrs.define(slots=False)
class TransformerCompileConfig(CompileConfig):
    block: TransformerBlockCompileConfig | None = None
    norm: CompileConfig | None = None
    final_residual: CompileConfig | None = None


class TransformerBlockDict[ModuleT: TransformerBlockBase](
    Float8Module,
    EPModule,
    DPCPModule,
    CPModule,
    ModuleBase,
    nn.ModuleDict,
    ModuleWithHFStateDictAdapter,
):
    def __getitem__(self, key: str) -> ModuleT:
        return cast("dict[str, ModuleT]", self._modules)[key]

    def values(self) -> ValuesView[ModuleT]:
        return cast("dict[str, ModuleT]", self._modules).values()

    def items(self) -> ItemsView[str, ModuleT]:
        return cast("dict[str, ModuleT]", self._modules).items()

    def get_activation_stats(
        self,
    ) -> dict[str, tuple[list[torch.Tensor], ReduceOp, TransformOp]]:
        activation_stats: dict[
            str, tuple[list[torch.Tensor], ReduceOp, TransformOp]
        ] = {}
        for module in self.values():
            for tag, (values, op, transform) in module.get_activation_stats().items():
                merged, merged_op, merged_transform = activation_stats.setdefault(
                    tag, ([], op, transform)
                )
                if op != merged_op or transform != merged_transform:
                    raise ValueError(f"Inconsistent reduction or transform for {tag}.")
                merged.extend(values)
        return activation_stats

    def get_timers(self) -> "dict[str, TimerRecord]":
        timers: dict[str, TimerRecord] = {}
        for module in self.values():
            for tag, timer in module.get_timers().items():
                if tag not in timers:
                    timers[tag] = copy.deepcopy(timer)
                    continue
                assert timer == timers[tag]
                timers[tag].call_count += timer.call_count
                timers[tag]._cpu_times.extend(timer._cpu_times)
                timers[tag]._cuda_events.extend(timer._cuda_events)
        return timers

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {
            f"{block_id}.{key}": value
            for block_id, block in self.items()
            for key, value in block.convert_state_dict_from_hf(
                {
                    key.removeprefix(f"{block_id}."): value
                    for key, value in state_dict.items()
                    if key.startswith(f"{block_id}.")
                },
                hf_format=hf_format,
            ).items()
        }

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {
            f"{block_id}.{key}": value
            for block_id, block in self.items()
            for key, value in block.convert_state_dict_to_hf(
                {
                    key.removeprefix(f"{block_id}."): value
                    for key, value in state_dict.items()
                    if key.startswith(f"{block_id}.")
                },
                hf_format=hf_format,
            ).items()
        }

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> Iterable[str]:
        return (
            *(
                f"{block_id}.{fqn}"
                for block_id, block in self.items()
                for fqn in block.hf_fqns(hf_format=hf_format)
            ),
        )

    def hf_fqn_to_shard_dim_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        return {
            f"{block_id}.{fqn}": dim
            for block_id, block in self.items()
            for fqn, dim in block.hf_fqn_to_shard_dim_mapping(
                hf_format=hf_format,
            ).items()
        }


class Transformer(
    Float8Module,
    EPModule,
    DPCPModule,
    CPModule,
    CompiledModuleBase[TransformerCompileConfig],
    Optimizer2dModule,
    ModuleBase,
    ModuleWithHFStateDictAdapter,
    ModuleWithCanonicalStateDictAdapter,
    abc.ABC,
):
    def __init__(self, config: TransformerConfigBase[Self]):
        super().__init__()
        self.config = config
        self.tok_embeddings = config.tok_embeddings.build_module()
        self.initial_residual = config.residual.build_initial_state()
        self.blocks: TransformerBlockDict[TransformerBlockBase] = TransformerBlockDict(
            {
                str(block_id): block_config.build_module(
                    block_index=block_id,
                    engram_index=(
                        config.engram_layers.index(block_id)
                        if block_id in config.engram_layers
                        else None
                    ),
                )
                for block_id, block_config in enumerate(config.blocks)
            }
        )
        self.norm: NormBase | None = (
            config.norm.build_module() if config.norm is not None else None
        )
        if (load_balancing_loss := config.load_balancing_loss) is not None:
            self.load_balancing_loss = load_balancing_loss.build_module()
        self.final_residual: FinalResidualRead[Any] = config.residual.build_final_read(
            dim=config.dim
        )

    def warm_up_buffers(self, *, max_position_idx: int | None = None) -> None:
        for block in self.blocks.values():
            block.warm_up_buffers(max_position_idx=max_position_idx)

    def _build_attention_mask(
        self,
        x: torch.Tensor,
        sequence_data: SequenceData,
    ) -> AttentionMask | None:
        # Single-mask callers fall back to GQA preparation for mixed layouts.
        shared_spec: _AttentionMaskSpec | None = None
        for wrapped_block in self.blocks.values():
            attention = unwrap_module(wrapped_block).attention
            if not (
                isinstance(attention, GroupedQueryAttention)
                and attention.sdpa_impl.requires_attention_mask
            ):
                continue
            spec = (
                attention.sdpa_impl.attention_mask_config,
                attention.config.causal,
            )
            if shared_spec is not None and spec != shared_spec:
                return None
            shared_spec = spec
        if shared_spec is None:
            return None
        mask_config, causal = shared_spec
        cp_size = self.cp_mesh.size() if self.cp_mesh is not None else 1
        global_length = x.size(0) * cp_size
        return mask_config.build_attention_mask(
            sequence_offsets=sequence_data.offsets,
            kv_sequence_offsets=sequence_data.offsets,
            q_length=global_length,
            kv_length=global_length,
            causal=causal,
        )

    def _build_attention_masks(
        self,
        x: torch.Tensor,
        sequence_data: SequenceData,
        *,
        attention_mask: AttentionMask | None = None,
    ) -> list[AttentionMask | None]:
        """Prepare one layout per visibility rule and select it for each layer."""
        if attention_mask is not None:
            return [attention_mask] * len(self.blocks)

        cp_size = self.cp_mesh.size() if self.cp_mesh is not None else 1
        global_length = x.size(0) * cp_size
        prepared: list[tuple[_AttentionMaskSpec, AttentionMask]] = []
        layer_masks: list[AttentionMask | None] = []
        for wrapped_block in self.blocks.values():
            block = unwrap_module(wrapped_block)
            attention = block.attention
            if not (
                isinstance(attention, GroupedQueryAttention)
                and attention.sdpa_impl.requires_attention_mask
            ):
                layer_masks.append(None)
                continue
            spec = (
                attention.sdpa_impl.attention_mask_config,
                attention.config.causal,
            )
            for previous_spec, previous_mask in prepared:
                if previous_spec == spec:
                    mask = previous_mask
                    break
            else:
                mask_config, causal = spec
                mask = mask_config.build_attention_mask(
                    sequence_offsets=sequence_data.offsets,
                    kv_sequence_offsets=sequence_data.offsets,
                    q_length=global_length,
                    kv_length=global_length,
                    causal=causal,
                )
                prepared.append((spec, mask))
            layer_masks.append(mask)
        return layer_masks

    def apply_activation_checkpointing(
        self, config: ActivationCheckpointingConfig
    ) -> Self:
        skip_last_n_blocks = config.skip_last_n_blocks
        num_layers = len(self.blocks)
        if skip_last_n_blocks > num_layers:
            raise ValueError(
                f"skip_last_n_blocks={skip_last_n_blocks} exceeds {num_layers} transformer layers."
            )
        for index, (block_id, block) in enumerate(self.blocks.items()):
            if index < num_layers - skip_last_n_blocks:
                self.blocks[block_id] = checkpoint_wrapper(block)
        return self

    def apply_compile(self, config: TransformerCompileConfig) -> Self:
        if config.block is not None:
            for block in self.blocks.values():
                block.apply_compile(config.block)
        if config.norm is not None:
            if self.norm is None:
                raise ValueError("Cannot compile an absent final norm")
            self.norm.apply_compile(config.norm)
        if config.final_residual is not None:
            self.final_residual.apply_compile(config.final_residual)
        super().apply_compile(config)
        return self

    @overload
    def forward(
        self,
        /,
        *,
        input_ids: Int[torch.Tensor, " t"],
        position_indices: (
            Int[torch.Tensor, " t"]
            | Int[torch.Tensor, "t 2"]
            | Int[torch.Tensor, "t 3"]
        ),
        max_position_idx: int,
        sequence_data: SequenceData,
        attention_mask: AttentionMask | None = None,
        padding_mask: Bool[torch.Tensor, " t"] | None = ...,
        routed_expert_ids: Integer[torch.Tensor, "t num_moe_layers top_k"] | None = ...,
        replay_token_mask: Bool[torch.Tensor, " t"] | None = ...,
        loss_scale_factor: float | Float[torch.Tensor, ""] | None = ...,
        state_caches: Sequence[AttentionStateCache] | None = ...,
        return_residual_state: None = None,
    ) -> Float[torch.Tensor, "t {self.config.dim}"]: ...

    @overload
    def forward(
        self,
        /,
        *,
        input_ids: Int[torch.Tensor, " t"],
        position_indices: (
            Int[torch.Tensor, " t"]
            | Int[torch.Tensor, "t 2"]
            | Int[torch.Tensor, "t 3"]
        ),
        max_position_idx: int,
        sequence_data: SequenceData,
        attention_mask: AttentionMask | None = None,
        padding_mask: Bool[torch.Tensor, " t"] | None = ...,
        routed_expert_ids: Integer[torch.Tensor, "t num_moe_layers top_k"] | None = ...,
        replay_token_mask: Bool[torch.Tensor, " t"] | None = ...,
        loss_scale_factor: float | Float[torch.Tensor, ""] | None = ...,
        state_caches: Sequence[AttentionStateCache] | None = ...,
        return_embeddings: bool,
        return_hidden_before_norm: bool,
        return_residual_state: bool | None = None,
    ) -> tuple[
        Float[torch.Tensor, "t {self.config.dim}"],
        Float[torch.Tensor, "t {self.config.dim}"] | None,
        Float[torch.Tensor, "t hidden_dim"] | None,
    ]: ...

    @overload
    def forward(
        self,
        /,
        *,
        input_ids: Int[torch.Tensor, " t"],
        position_indices: (
            Int[torch.Tensor, " t"]
            | Int[torch.Tensor, "t 2"]
            | Int[torch.Tensor, "t 3"]
        ),
        max_position_idx: int,
        sequence_data: SequenceData,
        attention_mask: AttentionMask | None = None,
        padding_mask: Bool[torch.Tensor, " t"] | None = ...,
        routed_expert_ids: Integer[torch.Tensor, "t num_moe_layers top_k"] | None = ...,
        replay_token_mask: Bool[torch.Tensor, " t"] | None = ...,
        loss_scale_factor: float | Float[torch.Tensor, ""] | None = ...,
        state_caches: Sequence[AttentionStateCache] | None = ...,
        return_embeddings: bool | None = None,
        return_hidden_before_norm: bool | None = None,
        return_residual_state: bool,
    ) -> tuple[
        Float[torch.Tensor, "t {self.config.dim}"],
        Float[torch.Tensor, "t {self.config.dim}"] | None,
        Float[torch.Tensor, "t hidden_dim"] | None,
    ]: ...

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        /,
        *,
        input_ids: Int[torch.Tensor, " t"],
        position_indices: (
            Int[torch.Tensor, " t"]
            | Int[torch.Tensor, "t 2"]
            | Int[torch.Tensor, "t 3"]
        ),
        max_position_idx: int,
        sequence_data: SequenceData,
        attention_mask: AttentionMask | None = None,
        padding_mask: Bool[torch.Tensor, " t"] | None = None,
        routed_expert_ids: Integer[torch.Tensor, "t num_moe_layers top_k"]
        | None = None,
        replay_token_mask: Bool[torch.Tensor, " t"] | None = None,
        loss_scale_factor: float | Float[torch.Tensor, ""] | None = None,
        state_caches: Sequence[AttentionStateCache] | None = None,
        return_embeddings: bool | None = None,
        return_hidden_before_norm: bool | None = None,
        return_residual_state: bool | None = None,
    ) -> (
        Float[torch.Tensor, "t {self.config.dim}"]
        | tuple[
            Float[torch.Tensor, "t {self.config.dim}"],
            Float[torch.Tensor, "t {self.config.dim}"] | None,
            Float[torch.Tensor, "t hidden_dim"] | None,
        ]
    ):
        x = self.tok_embeddings(input_ids)
        if return_embeddings:
            embeddings = x
        x, residual_state = self.blocks_forward(
            x,
            input_ids=input_ids,
            position_indices=position_indices,
            max_position_idx=max_position_idx,
            sequence_data=sequence_data,
            attention_mask=attention_mask,
            padding_mask=padding_mask,
            routed_expert_ids=routed_expert_ids,
            replay_token_mask=replay_token_mask,
            loss_scale_factor=loss_scale_factor,
            state_caches=state_caches,
            return_residual_state=return_residual_state is True,
        )
        if return_residual_state:
            hidden_state = cast("torch.Tensor", residual_state)
        elif return_hidden_before_norm:
            hidden_state = x
        else:
            hidden_state = None
        if self.norm is not None:
            x = self.norm(x)
        return (
            x
            if return_embeddings is None
            and return_hidden_before_norm is None
            and return_residual_state is None
            else (
                x,
                embeddings if return_embeddings else None,
                hidden_state,
            )
        )

    def transform_2d(
        self, state_dict: dict[str, Tensor]
    ) -> dict[str, Optimizer2DParam]:
        result: dict[str, Optimizer2DParam] = {}
        for block_id, block in self.blocks.items():
            prefix = f"blocks.{block_id}."
            block_sd = {
                key.removeprefix(prefix): value
                for key, value in state_dict.items()
                if key.startswith(prefix)
            }
            if block_sd:
                for key, value in block.transform_2d(block_sd).items():
                    result[f"blocks.{block_id}.{key}"] = value
        return result

    def reverse_transform_2d(self, state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
        result: dict[str, Tensor] = {}
        for block_id, block in self.blocks.items():
            prefix = f"blocks.{block_id}."
            block_sd = {
                key.removeprefix(prefix): value
                for key, value in state_dict.items()
                if key.startswith(prefix)
            }
            if block_sd:
                for key, value in block.reverse_transform_2d(block_sd).items():
                    result[f"blocks.{block_id}.{key}"] = value
        return result

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {
            **{
                f"tok_embeddings.{key.removeprefix('embed_tokens.')}": value
                for key, value in state_dict.items()
                if key.startswith("embed_tokens.")
            },
            **{
                f"blocks.{key}": value
                for key, value in self.blocks.convert_state_dict_from_hf(
                    {
                        key.removeprefix("layers."): value
                        for key, value in state_dict.items()
                        if key.startswith("layers.")
                    },
                    hf_format=hf_format,
                ).items()
            },
            **{
                key: value
                for key, value in state_dict.items()
                if key.startswith("norm.") and self.norm is not None
            },
            **{
                f"final_residual.{key}": value
                for key, value in self.final_residual.convert_state_dict_from_hf(
                    state_dict,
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
            **{
                f"embed_tokens.{key.removeprefix('tok_embeddings.')}": value
                for key, value in state_dict.items()
                if key.startswith("tok_embeddings.")
            },
            **{
                f"layers.{key}": value
                for key, value in self.blocks.convert_state_dict_to_hf(
                    {
                        key.removeprefix("blocks."): value
                        for key, value in state_dict.items()
                        if key.startswith("blocks.")
                    },
                    hf_format=hf_format,
                ).items()
            },
            **{
                key: value
                for key, value in state_dict.items()
                if key.startswith("norm.") and self.config.norm is not None
            },
            **self.final_residual.convert_state_dict_to_hf(
                {
                    key.removeprefix("final_residual."): value
                    for key, value in state_dict.items()
                    if key.startswith("final_residual.")
                },
                hf_format=hf_format,
            ),
        }

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> Iterable[str]:
        return (
            *(
                f"embed_tokens.{fqn}"
                for fqn, _ in get_named_parameters(self.tok_embeddings)
            ),
            *(f"layers.{fqn}" for fqn in self.blocks.hf_fqns(hf_format=hf_format)),
            *(
                (f"norm.{fqn}" for fqn, _ in get_named_parameters(self.norm))
                if self.norm is not None
                else ()
            ),
            *self.final_residual.hf_fqns(hf_format=hf_format),
        )

    def hf_fqn_to_shard_dim_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        return {
            **{
                f"embed_tokens.{fqn}": 0
                for fqn, _ in get_named_parameters(self.tok_embeddings)
            },
            **{
                f"layers.{fqn}": dim
                for fqn, dim in self.blocks.hf_fqn_to_shard_dim_mapping(
                    hf_format=hf_format,
                ).items()
            },
            **(
                {f"norm.{fqn}": 0 for fqn, _ in get_named_parameters(self.norm)}
                if self.norm is not None
                else {}
            ),
            **self.final_residual.hf_fqn_to_shard_dim_mapping(
                hf_format=hf_format,
            ),
        }

    blocks: TransformerBlockDict[DenseTransformerBlock | SparseTransformerBlock]

    @jaxtyped(typechecker=beartype)
    def blocks_forward(
        self,
        x: Float[torch.Tensor, "t {self.config.dim}"],
        /,
        *,
        input_ids: Int[torch.Tensor, " t"] | None = None,
        position_indices: (
            Int[torch.Tensor, " t"]
            | Int[torch.Tensor, "t 2"]
            | Int[torch.Tensor, "t 3"]
        ),
        max_position_idx: int,
        sequence_data: SequenceData,
        attention_mask: AttentionMask | None = None,
        padding_mask: Bool[torch.Tensor, " t"] | None = None,
        routed_expert_ids: Integer[torch.Tensor, "t num_moe_layers top_k"]
        | None = None,
        replay_token_mask: Bool[torch.Tensor, " t"] | None = None,
        loss_scale_factor: float | Float[torch.Tensor, ""] | None = None,
        state_caches: Sequence[AttentionStateCache] | None = None,
        return_residual_state: bool = False,
    ) -> tuple[Float[torch.Tensor, "t {self.config.dim}"], ResidualReadInput | None]:
        if state_caches is not None and len(state_caches) != len(self.blocks):
            raise ValueError(
                "Expected one attention state cache per transformer block."
            )
        layer_masks = self._build_attention_masks(
            x, sequence_data, attention_mask=attention_mask
        )
        compute_load_balancing_loss = (
            self.config.load_balancing_loss is not None and torch.is_grad_enabled()
        )
        block_expert_score_sums: list[torch.Tensor] = []
        block_num_tokens_per_expert: list[torch.Tensor] = []
        block_z_losses: list[torch.Tensor] = []
        read_input: ResidualReadInput = (
            self.initial_residual(x) if self.initial_residual is not None else x
        )
        # Routing's layer axis enumerates MoE blocks in execution order.
        moe_index = 0
        for block_index, (block, block_mask) in enumerate(
            zip(self.blocks.values(), layer_masks, strict=True)
        ):
            state_cache = (
                state_caches[block_index] if state_caches is not None else None
            )
            if isinstance(
                unwrapped_block := unwrap_module(block), SparseTransformerBlock
            ):
                # Checkpoint retains this execution's layer inputs, not mutable router state.
                read_input, expert_score_sums, num_tokens_per_expert, z_loss = cast(
                    "SparseTransformerBlock", block
                )(
                    read_input,
                    input_ids=input_ids,
                    position_indices=position_indices,
                    max_position_idx=max_position_idx,
                    sequence_data=sequence_data,
                    attention_mask=block_mask,
                    padding_mask=padding_mask,
                    loss_scale_factor=loss_scale_factor,
                    routed_expert_ids=(
                        routed_expert_ids[:, moe_index]
                        if routed_expert_ids is not None
                        else None
                    ),
                    replay_token_mask=replay_token_mask,
                    state_cache=state_cache,
                )
                moe_index += 1
                if compute_load_balancing_loss:
                    block_expert_score_sums.append(expert_score_sums)
                    block_num_tokens_per_expert.append(num_tokens_per_expert)
                if (
                    unwrapped_block.config.z_loss is not None
                    and torch.is_grad_enabled()
                ):
                    assert z_loss is not None
                    block_z_losses.append(z_loss)
            else:
                read_input = cast(
                    "ResidualReadInput",
                    block(
                        read_input,
                        input_ids=input_ids,
                        position_indices=position_indices,
                        max_position_idx=max_position_idx,
                        sequence_data=sequence_data,
                        attention_mask=block_mask,
                        padding_mask=padding_mask,
                        loss_scale_factor=loss_scale_factor,
                        state_cache=state_cache,
                    ),
                )
        x = self.final_residual(read_input)
        if block_z_losses:
            x = attach_z_losses(x, block_z_losses)
        if compute_load_balancing_loss:
            assert self.load_balancing_loss is not None
            x = self.load_balancing_loss(
                x,
                expert_score_sums_list=block_expert_score_sums,
                num_tokens_per_expert_list=block_num_tokens_per_expert,
                scale_factor=loss_scale_factor,
            )
        return x, read_input if return_residual_state else None

    def fsdp_shard_tok_embeddings_and_blocks(
        self, config: FSDPConfig, parallel_dims: ParallelDims
    ) -> None:
        fsdp_mesh = parallel_dims.meshes["fsdp"]
        config.fully_shard(
            self.tok_embeddings,
            mesh=fsdp_mesh,
            reshard_after_forward=config.reshard_after_forward,
        )
        for module in self.modules():
            if not isinstance(module, NgramEmbeddingBase):
                continue
            embedding = module.apply_embedding_vocab_parallelism(
                parallel_dims.meshes["embp"]
            )
            if isinstance(config, FSDP2Config):
                if (
                    embedding.num_embeddings
                    <= (embedding.world_size - 1) * embedding.chunk_size
                ):
                    raise ValueError(
                        "FSDP2 vocab-parallel embedding requires nonempty row shards"
                    )
                if config.mp_policy.reduce_dtype == "float16":
                    raise ValueError(
                        "FSDP2 vocab-parallel embedding requires float32 or bfloat16 "
                        "gradient reduction: singleton float16 reduction in the "
                        "current PyTorch applies gradient_divide_factor twice"
                    )
            embedding_module = config.fully_shard(
                embedding,
                mesh=parallel_dims.meshes["embfsdp"],
                reshard_after_forward=config.reshard_after_forward,
                # Keep the FSDP placement distinct from vocab's Shard(0).
                shard_placement_fn=lambda _: Shard(1),
            )
            assert not isinstance(embedding_module, list)
            embedding_module.set_gradient_divide_factor(
                parallel_dims.fsdp_gradient_divide_factor
            )
        for block in self.blocks.values():
            if isinstance(
                unwrapped_block := unwrap_module(block), SparseTransformerBlock
            ):
                experts = unwrapped_block.feed_forward.experts
                shard_placement_fn = experts.shard_placement_fn
                if parallel_dims.ep_enabled:
                    efsdp_mesh = parallel_dims.meshes["efsdp"]
                    experts_module = config.fully_shard(
                        experts,
                        mesh=efsdp_mesh,
                        reshard_after_forward=config.reshard_after_forward,
                        shard_placement_fn=shard_placement_fn,
                    )
                    assert not isinstance(experts_module, list)
                    experts_module.set_gradient_divide_factor(
                        parallel_dims.fsdp_gradient_divide_factor
                    )
            else:
                shard_placement_fn = None
            config.fully_shard(
                block,
                mesh=fsdp_mesh,
                reshard_after_forward=config.reshard_after_forward,
                shard_placement_fn=shard_placement_fn,
            )
