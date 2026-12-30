# flake8: noqa: F722
import math
from collections.abc import Iterable
from typing import (
    Any,
    ClassVar,
    Generic,
    Protocol,
    Self,
    TypeVar,
    overload,
    runtime_checkable,
)

import attrs
import torch
import tyro
from beartype import beartype
from jaxtyping import Bool, Float, Int, Integer
from torch import Tensor

from ydt_core.adapters import (
    ModelWithHFStateDictAdapter,
    get_named_modules,
    get_named_parameters,
)
from ydt_core.compile import CompileConfig
from ydt_core.data.batch import Batch, LMBatchBase, SequenceData
from ydt_core.data.sample import LMSample
from ydt_core.distributed.activation_checkpointing import (
    ActivationCheckpointingConfig,
    ActivationCheckpointingProtocol,
    unwrap_module,
)
from ydt_core.distributed.context_parallel import CPModule
from ydt_core.distributed.expert_parallel import EPModule
from ydt_core.distributed.fsdp import (
    FSDPConfig,
    FSDPModule,
)
from ydt_core.distributed.parallel_dims import ParallelDims
from ydt_core.experimental.optim.optimizers2d.optimizer2d_module import (
    Optimizer2dModule,
)
from ydt_core.experimental.optim.optimizers2d.param import Optimizer2DParam
from ydt_core.fp8 import Float8Module
from ydt_core.hf_format import HFFormat
from ydt_core.jaxtyping import jaxtyped
from ydt_core.logging.metrics.metric import ReduceOp
from ydt_core.nn import flops
from ydt_core.nn.initialization import BASE_INIT_STD, WeightInitConfig
from ydt_core.nn.modules import ModuleConfigBase, output, replace_if_missing
from ydt_core.nn.modules.attention.mask import AttentionMask
from ydt_core.nn.modules.block import TransformerBlockBase
from ydt_core.nn.modules.moe import MoE
from ydt_core.nn.modules.output import (
    ModuleWithOutputFunctionSupport,
    OutputFunction,
    OutputHead,
)
from ydt_core.nn.modules.transformer import (
    Transformer,
    TransformerCompileConfig,
    TransformerConfig,
    TransformerConfigBase,
)
from ydt_core.optimizations import OptimizationsConfig

from . import ModelBase


def fill_transformer_defaults[ConfigT: TransformerConfigBase[Transformer]](
    transformer: ConfigT,
    self: "LanguageModelConfigBase[LanguageModel]",
) -> ConfigT:
    transformer = replace_if_missing(
        transformer, dim=self.dim, num_token_embeddings=self.num_token_embeddings
    )
    if transformer is tyro.constructors.MISSING_NONPROP:
        return transformer
    return attrs.evolve(transformer, base_init_std=self.base_init_std)


LanguageModelModuleT_co = TypeVar(
    "LanguageModelModuleT_co", bound="LanguageModel", covariant=True
)


@attrs.define(slots=False)
class LanguageModelConfigBase(
    ModuleConfigBase[LanguageModelModuleT_co, SequenceData],
    Generic[LanguageModelModuleT_co],  # noqa: UP046
):
    dim: int = tyro.MISSING
    num_token_embeddings: int = tyro.MISSING
    base_init_std: float = BASE_INIT_STD
    logit_softcap: float | None = attrs.field(
        default=None,
        validator=attrs.validators.optional(
            attrs.validators.and_(attrs.validators.gt(0), attrs.validators.lt(math.inf))
        ),
    )

    transformer: TransformerConfigBase[Transformer] = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def flops_per_batch(
        self,
        sequence_data: SequenceData,
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        """Add one vocabulary head: forward projection plus two adjoint GEMMs.

        The head costs 6NDV (N tokens, D=dim, V=num_token_embeddings).
        """
        sequence_lengths = sequence_data.lengths_cpu.tolist()
        if not sum(sequence_lengths):
            return flops.FlopCount()
        return self.transformer.flops_per_batch(
            sequence_lengths, precision=precision
        ) + output.flops_per_batch(
            sequence_lengths,
            self.dim,
            self.num_token_embeddings,
            precision=precision,
        )

    def recompute_flops_per_batch(
        self,
        sequence_data: SequenceData,
        config: ActivationCheckpointingConfig | None = None,
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
        recompute_logits: bool = False,
    ) -> flops.FlopCount:
        """Count checkpointed blocks and optional Liger logits replay independently."""
        sequence_lengths = sequence_data.lengths_cpu.tolist()
        total = self.transformer.recompute_flops_per_batch(
            sequence_lengths, config, precision=precision
        )
        if recompute_logits:
            total += output.recompute_flops_per_batch(
                sequence_lengths,
                self.dim,
                self.num_token_embeddings,
                precision=precision,
            )
        return total


@attrs.define(slots=False)
class LanguageModelConfig(LanguageModelConfigBase["LanguageModel"]):
    type: ClassVar = "Native"
    transformer: TransformerConfig = attrs.field(
        default=tyro.constructors.MISSING_NONPROP,
        converter=attrs.Converter(fill_transformer_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def build_module(self) -> "LanguageModel":
        return LanguageModel(self)


@attrs.define(slots=False)
class LanguageModelCompileConfig(CompileConfig):
    transformer: TransformerCompileConfig | None = None


@attrs.define(slots=False)
class LanguageModelOptimizationsConfig(OptimizationsConfig[LanguageModelCompileConfig]):
    compile: LanguageModelCompileConfig | None = None


@runtime_checkable
class ModuleWithForwardHiddenProtocol[BatchT: Batch](Protocol):
    def forward_hidden(
        self,
        /,
        *,
        batch: BatchT,
        loss_scale_factor: float | Float[torch.Tensor, ""] | None = None,
        return_embeddings: bool = False,
        return_hidden_before_norm: bool = False,
        return_residual_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]: ...
    def forward_output(
        self,
        x: torch.Tensor,
        *,
        output_function: OutputFunction[BatchT] | None = None,
        batch: BatchT | None = None,
        detach_parameters: bool = False,
    ) -> torch.Tensor: ...


class LanguageModel(
    Float8Module,
    EPModule,
    FSDPModule,
    CPModule,
    Optimizer2dModule,
    ModelBase[LMBatchBase[LMSample], torch.Tensor, LanguageModelCompileConfig],
    ModuleWithOutputFunctionSupport[LMBatchBase[LMSample]],
    ModuleWithForwardHiddenProtocol[LMBatchBase[LMSample]],
    ActivationCheckpointingProtocol,
    ModelWithHFStateDictAdapter,
):
    config: LanguageModelConfigBase["LanguageModel"]

    def __init__(self, config: "LanguageModelConfigBase[LanguageModel]"):
        super().__init__(config=config)
        self.transformer = config.transformer.build_module()
        self.output = OutputHead(
            config.dim,
            config.num_token_embeddings,
            bias=False,
            initialization=WeightInitConfig(input_std=config.base_init_std),
            logit_softcap=config.logit_softcap,
        )

    @property
    def module_fqn_to_index_mapping(self) -> dict[str, int]:
        return {
            module_fqn: (
                1 + int(module_fqn.split(".")[2])
                if module_fqn.startswith("transformer.blocks.")
                else 0
            )
            for module_fqn, _ in get_named_modules(self)
        }

    def warm_up_buffers(self, *, max_position_idx: int | None = None) -> None:
        self.transformer.warm_up_buffers(max_position_idx=max_position_idx)

    def transform_2d(
        self, state_dict: dict[str, Tensor]
    ) -> dict[str, Optimizer2DParam]:
        transformer_sd = {
            key.removeprefix("transformer."): value
            for key, value in state_dict.items()
            if key.startswith("transformer.")
        }
        return {
            f"transformer.{key}": value
            for key, value in self.transformer.transform_2d(transformer_sd).items()
        }

    def reverse_transform_2d(self, state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
        transformer_sd = {
            key.removeprefix("transformer."): value
            for key, value in state_dict.items()
            if key.startswith("transformer.")
        }
        return {
            f"transformer.{key}": value
            for key, value in self.transformer.reverse_transform_2d(
                transformer_sd
            ).items()
        }

    @overload
    def forward(
        self,
        /,
        *,
        input_ids: Int[torch.Tensor, " t"],
        position_indices: Int[torch.Tensor, " t"] | Int[torch.Tensor, "t 3"],
        max_position_idx: int,
        sequence_data: SequenceData,
        attention_mask: AttentionMask | None = ...,
        padding_mask: Bool[torch.Tensor, " t"] | None = ...,
        routed_expert_ids: Integer[torch.Tensor, "t num_moe_layers top_k"] | None = ...,
        replay_token_mask: Bool[torch.Tensor, " t"] | None = ...,
        loss_scale_factor: float | Float[torch.Tensor, ""] | None = ...,
    ) -> Float[torch.Tensor, "t {self.output.out_features}"]: ...

    @overload
    def forward(
        self,
        /,
        *,
        batch: LMBatchBase[LMSample],
        loss_scale_factor: float | Float[torch.Tensor, ""] | None = ...,
    ) -> Float[torch.Tensor, "t {self.output.out_features}"]: ...

    @overload
    def forward(
        self,
        /,
        *,
        batch: LMBatchBase[LMSample],
        output_function: OutputFunction[LMBatchBase[LMSample]],
        loss_scale_factor: float | Float[torch.Tensor, ""] | None = None,
    ) -> torch.Tensor: ...

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        /,
        *,
        batch: LMBatchBase[LMSample] | None = None,
        input_ids: Int[torch.Tensor, " t"] | None = None,
        position_indices: (
            Int[torch.Tensor, " t"] | Int[torch.Tensor, "t 3"] | None
        ) = None,
        max_position_idx: int | None = None,
        sequence_data: SequenceData | None = None,
        attention_mask: AttentionMask | None = None,
        padding_mask: Bool[torch.Tensor, " t"] | None = None,
        routed_expert_ids: Integer[torch.Tensor, "t num_moe_layers top_k"]
        | None = None,
        replay_token_mask: Bool[torch.Tensor, " t"] | None = None,
        loss_scale_factor: float | Float[torch.Tensor, ""] | None = None,
        output_function: OutputFunction[LMBatchBase[LMSample]] | None = None,
    ) -> torch.Tensor:
        """Perform a forward pass through a language model."""
        if batch is not None:
            input_ids = batch.input_ids
            position_indices = batch.position_indices
            max_position_idx = batch.max_position_idx
            sequence_data = batch.sequence_data
            padding_mask = batch.padding_mask
            attention_mask = batch.attention_mask
            routed_expert_ids = batch.routed_expert_ids
            replay_token_mask = batch.replay_token_mask
        else:
            assert input_ids is not None
            assert position_indices is not None
            assert max_position_idx is not None
            assert sequence_data is not None
        x = self.transformer(
            input_ids=input_ids,
            position_indices=position_indices,
            max_position_idx=max_position_idx,
            sequence_data=sequence_data,
            attention_mask=attention_mask,
            padding_mask=padding_mask,
            routed_expert_ids=routed_expert_ids,
            replay_token_mask=replay_token_mask,
            loss_scale_factor=loss_scale_factor,
        )
        if output_function is not None:
            if batch is None:
                raise ValueError("Output function requires batch")
            return self.forward_output(x, output_function=output_function, batch=batch)
        x = self.forward_output(x)
        self.save_activation_stat("logits", x, ReduceOp.ABSMAX)
        return x

    @jaxtyped(typechecker=beartype)
    def forward_hidden(
        self,
        /,
        *,
        batch: LMBatchBase[LMSample],
        loss_scale_factor: float | Float[torch.Tensor, ""] | None = None,
        return_embeddings: bool = False,
        return_hidden_before_norm: bool = False,
        return_residual_state: bool = False,
    ) -> tuple[
        Float[torch.Tensor, "t {self.config.dim}"],
        Float[torch.Tensor, "t {self.config.dim}"] | None,
        Float[torch.Tensor, "t hidden_dim"] | None,
    ]:
        return self.transformer(
            input_ids=batch.input_ids,
            position_indices=batch.position_indices,
            max_position_idx=batch.max_position_idx,
            sequence_data=batch.sequence_data,
            attention_mask=batch.attention_mask,
            padding_mask=batch.padding_mask,
            routed_expert_ids=batch.routed_expert_ids,
            replay_token_mask=batch.replay_token_mask,
            loss_scale_factor=loss_scale_factor,
            return_embeddings=return_embeddings,
            return_hidden_before_norm=return_hidden_before_norm,
            return_residual_state=return_residual_state,
        )

    def forward_output(
        self,
        x: torch.Tensor,
        *,
        output_function: OutputFunction[LMBatchBase[LMSample]] | None = None,
        batch: LMBatchBase[LMSample] | None = None,
        detach_parameters: bool = False,
    ) -> torch.Tensor:
        return self.output(
            x,
            output_function=output_function,
            batch=batch,
            detach_parameters=detach_parameters,
        )

    def apply_compile(self, config: LanguageModelCompileConfig) -> Self:
        if config.transformer is not None:
            self.transformer.apply_compile(config.transformer)
        super().apply_compile(config)
        return self

    def fsdp_shard(self, config: FSDPConfig, parallel_dims: ParallelDims) -> None:
        fsdp_mesh = parallel_dims.meshes["fsdp"]
        self.transformer.fsdp_shard_tok_embeddings_and_blocks(config, parallel_dims)
        output_modules = (
            self.transformer.final_residual,
            self.transformer.norm,
            self.output,
        )
        config.fully_shard(
            [module for module in output_modules if module is not None],
            mesh=fsdp_mesh,
            reshard_after_forward=False,
        )
        config.fully_shard(
            self,
            mesh=fsdp_mesh,
            reshard_after_forward=False,
        )

    def fsdp_init(
        self,
        root_module: torch.nn.Module,
        config: FSDPConfig,
        parallel_dims: ParallelDims,
    ) -> None:
        prev_fsdp_modules: list[torch.nn.Module] | None = None
        output_modules = (
            self.output,
            self.transformer.norm,
            self.transformer.final_residual,
        )
        for modules in (
            [module for module in output_modules if module is not None],
            *((block,) for block in reversed((*self.transformer.blocks.values(),))),
            (self.transformer.tok_embeddings,),
        ):
            fsdp_modules: list[torch.nn.Module] = []
            for module in modules:
                fsdp_modules.append(module)
                if (
                    isinstance(module := unwrap_module(module), TransformerBlockBase)
                    and isinstance(module.feed_forward, MoE)
                    and parallel_dims.ep_enabled
                ):
                    fsdp_modules.append(module.feed_forward.experts)
            if prev_fsdp_modules is not None:
                for prev_fsdp_module in prev_fsdp_modules:
                    config.set_backward_prefetch(prev_fsdp_module, fsdp_modules)
            prev_fsdp_modules = fsdp_modules

    def apply_activation_checkpointing(
        self, config: ActivationCheckpointingConfig
    ) -> Self:
        self.transformer.apply_activation_checkpointing(config)
        return self

    def hf_fqn_to_index_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        return {
            fqn: 1 + int(fqn.split(".")[2]) if fqn.startswith("model.layers.") else 0
            for fqn in self.hf_fqns(hf_format=hf_format)
        }

    def build_hf_config_dict(
        self,
        *,
        dtype: str | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError

    @property
    def canonical_fqn_to_index_mapping(self) -> dict[str, int]:
        return {
            fqn: (
                1 + int(fqn.split(".")[2])
                if fqn.startswith("transformer.blocks.")
                else 0
            )
            for fqn in self.canonical_fqns
        }

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {
            **{
                f"transformer.{key}": value
                for key, value in self.transformer.convert_state_dict_from_hf(
                    {
                        key.removeprefix("model."): value
                        for key, value in state_dict.items()
                        if key.startswith("model.")
                    },
                    hf_format=hf_format,
                ).items()
            },
            **{
                f"output.{key.removeprefix('lm_head.')}": value
                for key, value in state_dict.items()
                if key.startswith("lm_head.")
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
                f"model.{key}": value
                for key, value in self.transformer.convert_state_dict_to_hf(
                    {
                        key.removeprefix("transformer."): value
                        for key, value in state_dict.items()
                        if key.startswith("transformer.")
                    },
                    hf_format=hf_format,
                ).items()
            },
            **{
                f"lm_head.{key.removeprefix('output.')}": value
                for key, value in state_dict.items()
                if key.startswith("output.")
            },
        }

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> Iterable[str]:
        return (
            *(f"model.{fqn}" for fqn in self.transformer.hf_fqns(hf_format=hf_format)),
            *(f"lm_head.{fqn}" for fqn, _ in get_named_parameters(self.output)),
        )

    def hf_fqn_to_shard_dim_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        return {
            **{
                f"model.{fqn}": dim
                for fqn, dim in self.transformer.hf_fqn_to_shard_dim_mapping(
                    hf_format=hf_format,
                ).items()
            },
            **{f"lm_head.{fqn}": 0 for fqn, _ in get_named_parameters(self.output)},
        }
