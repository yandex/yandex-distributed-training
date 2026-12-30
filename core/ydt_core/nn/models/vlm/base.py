# flake8: noqa: F722, RUF100
from collections.abc import Iterable
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar, Self, cast

import attrs
import torch
import tyro
from beartype import beartype
from jaxtyping import Float
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
)
from torch.distributed.device_mesh import DeviceMesh
from transformers import PreTrainedConfig

from ydt_core.adapters import ModelWithHFStateDictAdapter, get_named_modules
from ydt_core.data.vlm.batch import VLMBatch
from ydt_core.distributed.activation_checkpointing import (
    ActivationCheckpointingConfig,
    ActivationCheckpointingProtocol,
)
from ydt_core.distributed.context_parallel import CPModule
from ydt_core.distributed.expert_parallel import EPConfig, EPModule
from ydt_core.distributed.fsdp import (
    FakeFSDPConfig,
    FSDPConfig,
    FSDPModule,
    YaFSDPConfig,
)
from ydt_core.distributed.parallel_dims import ParallelDims
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.stage_controller import (
    StageController,
    is_pp_meta_run,
)
from ydt_core.experimental.optim.optimizers2d.optimizer2d_module import (
    Optimizer2dModule,
)
from ydt_core.experimental.optim.optimizers2d.param import Optimizer2DParam
from ydt_core.fp8 import Float8Config, Float8Module
from ydt_core.hf_format import HFFormat
from ydt_core.jaxtyping import jaxtyped
from ydt_core.logging.metrics.metric import ReduceOp
from ydt_core.nn import flops
from ydt_core.nn.models import LanguageModelConfigRegistry, ModelBase
from ydt_core.nn.models.language_model import (
    LanguageModelCompileConfig,
    ModuleWithForwardHiddenProtocol,
)
from ydt_core.nn.modules import ModuleConfigBase
from ydt_core.nn.modules.output import ModuleWithOutputFunctionSupport, OutputFunction
from ydt_core.nn.modules.vision.adapter import AdapterConfigRegistry
from ydt_core.nn.modules.vision.configs import VisionEncoderConfigRegistry
from ydt_core.nn.modules.vision.multimodal_input_embedding import (
    BalancedMultimodalInputEmbedding,
    ClassicMultimodalInputEmbedding,
    MultimodalInputEmbedding,
)

if TYPE_CHECKING:
    from ydt_core.nn.modules.vision.adapter import ConcatMLP, PatchMerger
    from ydt_core.nn.modules.vision.mistral_projector import MistralMultiModalProjector

_VISION_TRANSFORMER_TAG = "vision_transformer"


def _replace_prefix(name: str, prefixes: dict[str, str]) -> str:
    for prefix in sorted(prefixes, key=len, reverse=True):
        if name.startswith(prefix):
            return prefixes[prefix] + name.removeprefix(prefix)
    return name


@attrs.define(slots=False)
class VLMConfig(ModuleConfigBase["VLM", VLMBatch]):
    type: ClassVar = "VLM"

    vision_encoder: VisionEncoderConfigRegistry = tyro.constructors.MISSING_NONPROP
    adapter: AdapterConfigRegistry = tyro.constructors.MISSING_NONPROP
    language_model: LanguageModelConfigRegistry = tyro.constructors.MISSING_NONPROP

    image_token_id: int = tyro.MISSING

    @property
    def hf_prefix_mapping(self) -> dict[str, str]:
        raise NotImplementedError(
            f"{type(self).__name__} does not define an HF weight layout"
        )

    def to_hf_config(self) -> PreTrainedConfig:
        raise NotImplementedError(
            f"{type(self).__name__} does not define an HF architecture"
        )

    def _vision_flops_per_batch(
        self,
        batch: VLMBatch,
        *,
        precision: flops.FlopPrecision,
        checkpoint: ActivationCheckpointingConfig | None = None,
    ) -> flops.FlopCount:
        cp = precision.context_parallel_size
        before_dispatch = batch.visual_sequence_data is None
        if batch.visual_sequence_data is not None:
            lengths = batch.visual_sequence_data.lengths_cpu.tolist()
            patches = sum(lengths) - batch.vision_pad_amount
        else:
            if not batch.vision_balancing or batch.image_grid_thw is None:
                raise ValueError("VLM FLOPs require visual sequence metadata")
            # Distributed dispatch adds one dummy image per compute rank.
            lengths = [t * h * w for t, h, w in batch.image_grid_thw.tolist()]
            if cp * precision.data_parallel_size > 1 or not lengths:
                lengths.append(self.adapter.spatial_merge_size**2)
            patches = sum(lengths)

        if checkpoint is None:
            vision = self.vision_encoder.flops_per_batch(lengths, precision=precision)
            adapter = self.adapter.flops_per_batch(patches, precision=precision)
        else:
            vision = self.vision_encoder.recompute_flops_per_batch(
                lengths, checkpoint, precision=precision
            )
            adapter = self.adapter.recompute_flops_per_batch(
                patches, checkpoint, precision=precision
            )
        if before_dispatch and cp * precision.data_parallel_size > 1:
            # Source grids give aggregate MFU. Local HFU needs the dispatch result.
            return flops.FlopCount(
                model=(vision.model + adapter.model) * cp, forward=None, backward=None
            )
        if cp == 1:
            return vision + adapter
        if batch.vision_balancing:
            # Dispatch describes one compute rank. The trainer divides group counts by CP.
            return (vision + adapter) * cp
        # Classic CP gathers all patches before every rank runs the adapter.
        return vision + replace(adapter * cp, model=adapter.model)

    def flops_per_batch(
        self,
        batch: VLMBatch,
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        return self.language_model.flops_per_batch(
            batch.sequence_data, precision=precision
        ) + self._vision_flops_per_batch(batch, precision=precision)

    def recompute_flops_per_batch(
        self,
        batch: VLMBatch,
        config: ActivationCheckpointingConfig | None = None,
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
        recompute_logits: bool = False,
    ) -> flops.FlopCount:
        decoder_layers = self.language_model.transformer.num_layers
        language_config = config
        if config is not None:
            layers = decoder_layers + self.vision_encoder.n_layers
            if config.skip_last_n_blocks > layers:
                raise ValueError("Checkpoint skip exceeds VLM transformer layers")
            language_config = attrs.evolve(
                config,
                skip_last_n_blocks=min(config.skip_last_n_blocks, decoder_layers),
            )
        total = self.language_model.recompute_flops_per_batch(
            batch.sequence_data,
            language_config,
            precision=precision,
            recompute_logits=recompute_logits,
        )
        if config is None:
            return total
        return total + self._vision_flops_per_batch(
            batch,
            precision=precision,
            checkpoint=attrs.evolve(
                config,
                skip_last_n_blocks=max(0, config.skip_last_n_blocks - decoder_layers),
            ),
        )

    def build_module(self) -> "VLM":
        return VLM(self)


class VLM(
    Optimizer2dModule,
    FSDPModule,
    Float8Module,
    CPModule,
    EPModule,
    ModelBase[VLMBatch, torch.Tensor, LanguageModelCompileConfig],
    ModuleWithOutputFunctionSupport[VLMBatch],
    ModuleWithForwardHiddenProtocol[VLMBatch],
    ActivationCheckpointingProtocol,
    ModelWithHFStateDictAdapter,
):
    config: VLMConfig

    def __init__(self, config: VLMConfig):
        super().__init__(config=config)
        self.vision_encoder = config.vision_encoder.build_module()
        self.adapter = config.adapter.build_module()
        self.language_model = config.language_model.build_module()
        self.image_token_id = config.image_token_id
        self._vision_input_dtype: torch.dtype | None = None
        self.multimodal_input_embedding: MultimodalInputEmbedding = (
            ClassicMultimodalInputEmbedding()
        )

    def enable_vision_balancing(self) -> Self:
        self.vision_encoder.disable_cp()
        if not isinstance(
            self.multimodal_input_embedding,
            BalancedMultimodalInputEmbedding,
        ):
            self.multimodal_input_embedding = BalancedMultimodalInputEmbedding(
                vision_encoder_config=self.config.vision_encoder,
                adapter_config=self.config.adapter,
            )
        if is_pp_meta_run():
            StageController().register_pp_module(
                self.vision_encoder,
                type(self.vision_encoder),
                [self.config.vision_encoder],
                {"cp_enabled": self.vision_encoder.cp_enabled},
                "GPU",
                op_name=_VISION_TRANSFORMER_TAG,
            )
        return self

    @property
    def module_fqn_to_index_mapping(self) -> dict[str, int]:
        return {
            **{
                f"language_model{f'.{fqn}' if fqn else ''}": index
                for fqn, index in self.language_model.module_fqn_to_index_mapping.items()
            },
            **{
                f"adapter{f'.{fqn}' if fqn else ''}": 0
                for fqn, _ in get_named_modules(self.adapter)
            },
            **{
                f"vision_encoder{f'.{fqn}' if fqn else ''}": 0
                for fqn, _ in get_named_modules(self.vision_encoder)
            },
        }

    def warm_up_buffers(self, *, max_position_idx: int | None = None) -> None:
        self.vision_encoder.warm_up_buffers()
        self.language_model.warm_up_buffers(max_position_idx=max_position_idx)

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        prefixes = {
            target: source for source, target in self.config.hf_prefix_mapping.items()
        }
        if len(prefixes) != len(self.config.hf_prefix_mapping):
            raise ValueError("HF prefix mapping must have unique target prefixes")
        state_dict = {
            _replace_prefix(key, prefixes): value for key, value in state_dict.items()
        }
        return {
            **{
                f"vision_encoder.{key}": value
                for key, value in self.vision_encoder.convert_state_dict_from_hf(
                    {
                        key.removeprefix("vision_encoder."): value
                        for key, value in state_dict.items()
                        if key.startswith("vision_encoder.")
                    },
                    hf_format=hf_format,
                ).items()
            },
            **{
                f"adapter.{key}": value
                for key, value in self.adapter.convert_state_dict_from_hf(
                    {
                        key.removeprefix("adapter."): value
                        for key, value in state_dict.items()
                        if key.startswith("adapter.")
                    },
                    hf_format=hf_format,
                ).items()
            },
            **{
                f"language_model.{key}": value
                for key, value in self.language_model.convert_state_dict_from_hf(
                    {
                        key.removeprefix("language_model."): value
                        for key, value in state_dict.items()
                        if key.startswith("language_model.")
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
    ) -> dict[str, torch.Tensor]:
        prefixes = self.config.hf_prefix_mapping
        return {
            **{
                _replace_prefix(f"vision_encoder.{fqn}", prefixes): tensor
                for fqn, tensor in self.vision_encoder.convert_state_dict_to_hf(
                    {
                        fqn.removeprefix("vision_encoder."): tensor
                        for fqn, tensor in state_dict.items()
                        if fqn.startswith("vision_encoder.")
                    },
                    hf_format=hf_format,
                ).items()
            },
            **{
                _replace_prefix(f"adapter.{fqn}", prefixes): tensor
                for fqn, tensor in self.adapter.convert_state_dict_to_hf(
                    {
                        fqn.removeprefix("adapter."): tensor
                        for fqn, tensor in state_dict.items()
                        if fqn.startswith("adapter.")
                    },
                    hf_format=hf_format,
                ).items()
            },
            **{
                _replace_prefix(f"language_model.{fqn}", prefixes): tensor
                for fqn, tensor in self.language_model.convert_state_dict_to_hf(
                    {
                        fqn.removeprefix("language_model."): tensor
                        for fqn, tensor in state_dict.items()
                        if fqn.startswith("language_model.")
                    },
                    hf_format=hf_format,
                ).items()
            },
        }

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> Iterable[str]:
        prefixes = self.config.hf_prefix_mapping
        return (
            *(
                _replace_prefix(f"vision_encoder.{fqn}", prefixes)
                for fqn in self.vision_encoder.hf_fqns(hf_format=hf_format)
            ),
            *(
                _replace_prefix(f"adapter.{fqn}", prefixes)
                for fqn in self.adapter.hf_fqns(hf_format=hf_format)
            ),
            *(
                _replace_prefix(f"language_model.{fqn}", prefixes)
                for fqn in self.language_model.hf_fqns(hf_format=hf_format)
            ),
        )

    def hf_fqn_to_shard_dim_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        prefixes = self.config.hf_prefix_mapping
        return {
            **{
                _replace_prefix(f"vision_encoder.{fqn}", prefixes): dim
                for fqn, dim in self.vision_encoder.hf_fqn_to_shard_dim_mapping(
                    hf_format=hf_format
                ).items()
            },
            **{
                _replace_prefix(f"adapter.{fqn}", prefixes): dim
                for fqn, dim in self.adapter.hf_fqn_to_shard_dim_mapping(
                    hf_format=hf_format
                ).items()
            },
            **{
                _replace_prefix(f"language_model.{fqn}", prefixes): dim
                for fqn, dim in self.language_model.hf_fqn_to_shard_dim_mapping(
                    hf_format=hf_format
                ).items()
            },
        }

    @property
    def canonical_fqn_to_index_mapping(self) -> dict[str, int]:
        return {
            **{
                f"language_model.{fqn}": index
                for fqn, index in self.language_model.canonical_fqn_to_index_mapping.items()
            },
            **{f"adapter.{fqn}": 0 for fqn in self.adapter.canonical_fqns},
            **{
                f"vision_encoder.{fqn}": 0 for fqn in self.vision_encoder.canonical_fqns
            },
        }

    def hf_fqn_to_index_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        prefixes = self.config.hf_prefix_mapping
        return {
            **{
                _replace_prefix(f"language_model.{fqn}", prefixes): index
                for fqn, index in self.language_model.hf_fqn_to_index_mapping(
                    hf_format=hf_format
                ).items()
            },
            **{
                _replace_prefix(f"adapter.{fqn}", prefixes): 0
                for fqn in self.adapter.hf_fqns(hf_format=hf_format)
            },
            **{
                _replace_prefix(f"vision_encoder.{fqn}", prefixes): 0
                for fqn in self.vision_encoder.hf_fqns(hf_format=hf_format)
            },
        }

    def build_hf_config_dict(
        self,
        *,
        dtype: str | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def prepare_input_embeddings(self, batch: VLMBatch) -> torch.Tensor:
        """Build text embeddings through the configured multimodal strategy."""
        token_embeddings, text_embeddings = (
            self.multimodal_input_embedding.prepare_text_embeddings(
                self.language_model.transformer.tok_embeddings,
                batch.input_ids,
            )
        )
        image_dtype_name = self.multimodal_input_embedding.image_dtype_name(
            self.vision_encoder,
            self._vision_input_dtype,
        )
        return self.multimodal_input_embedding(
            self.vision_encoder,
            self.adapter,
            token_embeddings,
            text_embeddings,
            batch,
            image_dtype_name,
        )

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        /,
        *,
        batch: VLMBatch,
        loss_scale_factor: float | Float[torch.Tensor, ""] | None = None,
        output_function: OutputFunction[VLMBatch] | None = None,
    ) -> torch.Tensor:
        x, *_ = self.forward_hidden(batch=batch, loss_scale_factor=loss_scale_factor)
        if output_function is not None:
            return self.forward_output(x, output_function=output_function, batch=batch)
        x = self.forward_output(x)
        self.save_activation_stat("logits", x, ReduceOp.ABSMAX)
        return x

    @jaxtyped(typechecker=beartype)
    def forward_hidden(
        self,
        /,
        *,
        batch: VLMBatch,
        loss_scale_factor: float | Float[torch.Tensor, ""] | None = None,
        return_embeddings: bool = False,
        return_hidden_before_norm: bool = False,
        return_residual_state: bool = False,
    ) -> tuple[
        Float[torch.Tensor, "t {self.language_model.config.dim}"],
        Float[torch.Tensor, "t {self.language_model.config.dim}"] | None,
        Float[torch.Tensor, "t hidden_dim"] | None,
    ]:
        if (
            return_hidden_before_norm
            and not return_residual_state
            and self.language_model.transformer.norm is None
        ):
            raise ValueError(
                "Gated residuals do not expose hidden states before a final norm"
            )
        x = self.prepare_input_embeddings(batch)
        if return_embeddings:
            embeddings = x
        x, residual_state = self.language_model.transformer.blocks_forward(
            x,
            position_indices=batch.position_indices,
            max_position_idx=batch.max_position_idx,
            sequence_data=batch.sequence_data,
            padding_mask=batch.padding_mask,
            routed_expert_ids=batch.routed_expert_ids,
            replay_token_mask=batch.replay_token_mask,
            loss_scale_factor=loss_scale_factor,
            input_ids=batch.input_ids,
            return_residual_state=return_residual_state,
        )
        if return_residual_state:
            hidden_state = cast("torch.Tensor", residual_state)
        elif return_hidden_before_norm:
            hidden_state = x
        else:
            hidden_state = None
        if self.language_model.transformer.norm is not None:
            x = self.language_model.transformer.norm(x)
        return (
            x,
            embeddings if return_embeddings else None,
            hidden_state,
        )

    def forward_output(
        self,
        x: torch.Tensor,
        *,
        output_function: OutputFunction[VLMBatch] | None = None,
        batch: VLMBatch | None = None,
        detach_parameters: bool = False,
    ) -> torch.Tensor:
        return self.language_model.output(
            x,
            output_function=output_function,
            batch=batch,
            detach_parameters=detach_parameters,
        )

    def apply_compile(self, config: LanguageModelCompileConfig) -> Self:
        self.language_model.apply_compile(config)
        return self

    def fsdp_shard(self, config: FSDPConfig, parallel_dims: ParallelDims) -> None:
        fsdp_mesh = parallel_dims.meshes["fsdp"]
        self._vision_input_dtype = config.mp_policy.get_mp_policy().param_dtype
        config.fully_shard(
            [self.vision_encoder, self.adapter],
            mesh=fsdp_mesh,
            reshard_after_forward=config.reshard_after_forward,
        )
        self.language_model.fsdp_shard(config, parallel_dims)
        config.fully_shard(
            self,
            mesh=fsdp_mesh,
            reshard_after_forward=False,
        )

        if isinstance(config, (YaFSDPConfig, FakeFSDPConfig)):
            config.set_forward_prefetch(
                self.vision_encoder, [self.language_model.transformer.tok_embeddings]
            )

    def fsdp_init(
        self,
        root_module: torch.nn.Module,
        config: FSDPConfig,
        parallel_dims: ParallelDims,
    ) -> None:
        self.language_model.fsdp_init(root_module, config, parallel_dims)
        if isinstance(config, (YaFSDPConfig, FakeFSDPConfig)):
            config.set_forward_prefetch(root_module, [self.vision_encoder])

    def apply_activation_checkpointing(
        self, config: ActivationCheckpointingConfig
    ) -> Self:
        skip_last_n_blocks = config.skip_last_n_blocks
        decoder_layers = len(self.language_model.transformer.blocks)
        encoder_layers = len(self.vision_encoder.blocks)
        num_layers = encoder_layers + decoder_layers
        if skip_last_n_blocks > num_layers:
            raise ValueError(
                f"skip_last_n_blocks={skip_last_n_blocks} exceeds {num_layers} transformer layers."
            )
        self.language_model = self.language_model.apply_activation_checkpointing(
            attrs.evolve(
                config, skip_last_n_blocks=min(skip_last_n_blocks, decoder_layers)
            )
        )
        self.adapter = cast(
            "ConcatMLP | PatchMerger | MistralMultiModalProjector",
            checkpoint_wrapper(self.adapter),
        )
        encoder_skip = max(0, skip_last_n_blocks - decoder_layers)
        for index, (block_id, block) in enumerate(self.vision_encoder.blocks.items()):
            if index < encoder_layers - encoder_skip:
                self.vision_encoder.blocks[block_id] = checkpoint_wrapper(block)
        return self

    def apply_ep(
        self,
        config: EPConfig,
        ep_mesh: DeviceMesh,
    ) -> None:
        self.ep_mesh = ep_mesh
        super().apply_ep(config, ep_mesh)

    def apply_float8(self, config: Float8Config) -> None:
        self.language_model.apply_float8(config)

    def transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, Optimizer2DParam]:
        result: dict[str, Optimizer2DParam] = {}
        for prefix, module in (
            ("language_model", self.language_model),
            ("vision_encoder", self.vision_encoder),
            ("adapter", self.adapter),
        ):
            sub_sd = {
                key.removeprefix(f"{prefix}."): value
                for key, value in state_dict.items()
                if key.startswith(f"{prefix}.")
            }
            if sub_sd:
                result.update(
                    {f"{prefix}.{k}": v for k, v in module.transform_2d(sub_sd).items()}
                )
        return result

    def reverse_transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        result: dict[str, torch.Tensor] = {}
        for prefix, module in (
            ("language_model", self.language_model),
            ("vision_encoder", self.vision_encoder),
            ("adapter", self.adapter),
        ):
            sub_sd = {
                key.removeprefix(f"{prefix}."): value
                for key, value in state_dict.items()
                if key.startswith(f"{prefix}.")
            }
            if sub_sd:
                result.update(
                    {
                        f"{prefix}.{k}": v
                        for k, v in module.reverse_transform_2d(sub_sd).items()
                    }
                )
        return result
