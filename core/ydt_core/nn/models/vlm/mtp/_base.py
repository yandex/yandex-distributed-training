from typing import Any, ClassVar

import attrs
import torch
import tyro

from ydt_core.data.vlm.batch import VLMBatch
from ydt_core.distributed.activation_checkpointing import ActivationCheckpointingConfig
from ydt_core.distributed.fsdp import (
    FakeFSDPConfig,
    FSDPConfig,
    YaFSDPConfig,
)
from ydt_core.distributed.parallel_dims import ParallelDims
from ydt_core.nn import flops
from ydt_core.nn.models.language_model import LanguageModelCompileConfig
from ydt_core.nn.models.mtp import ModelWithMTPBase, ModelWithMTPHeadConfigBase
from ydt_core.nn.models.vlm import VLMConfigRegistry
from ydt_core.nn.models.vlm.base import VLM
from ydt_core.nn.modules import output, replace_if_missing
from ydt_core.nn.modules.block import (
    SparseTransformerBlockConfigBase,
    TransformerBlockBase,
    TransformerBlockConfigBase,
)
from ydt_core.nn.modules.mtp import MTPHeadConfig
from ydt_core.nn.modules.residual.gated import GatedResidualConfig
from ydt_core.nn.modules.residual.standard import StandardResidualConfig
from ydt_core.nn.modules.transformer import (
    HybridBlockTransformerConfigBase,
    UniformBlockTransformerConfigBase,
)


@attrs.define(slots=False)
class VLMWithMTPConfigBase(
    ModelWithMTPHeadConfigBase[VLMBatch, LanguageModelCompileConfig]
):
    base: VLMConfigRegistry = tyro.constructors.MISSING_NONPROP

    def build_module(self) -> "VLMWithMTP":
        return VLMWithMTP(self)

    def flops_per_batch(
        self,
        batch: VLMBatch,
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        text_lengths = batch.sequence_data.lengths_cpu.tolist()
        language = self.base.language_model
        return (
            self.base.flops_per_batch(batch, precision=precision)
            + self.mtp.flops_per_batch(text_lengths, precision=precision.without_fp8())
            + output.flops_per_batch(
                text_lengths,
                language.dim,
                language.num_token_embeddings,
                weight_grad=not self.mtp.stop_grad_base_model,
                precision=precision,
            )
        )

    def recompute_flops_per_batch(
        self,
        batch: VLMBatch,
        config: ActivationCheckpointingConfig | None = None,
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
        recompute_logits: bool = False,
    ) -> flops.FlopCount:
        text_lengths = batch.sequence_data.lengths_cpu.tolist()
        total = self.base.recompute_flops_per_batch(
            batch,
            config,
            precision=precision,
            recompute_logits=recompute_logits,
        )
        if config is not None and not config.skip_mtp:
            total += self.mtp.flops_per_batch(
                text_lengths, precision=precision.without_fp8()
            ).forward_count()
        if recompute_logits:
            language = self.base.language_model
            total += output.recompute_flops_per_batch(
                text_lengths,
                language.dim,
                language.num_token_embeddings,
                precision=precision,
            )
        return total


@attrs.define(slots=False)
class VLMWithMTPConfig(VLMWithMTPConfigBase):
    type: ClassVar[str] = "Native"

    @staticmethod
    def _fill_mtp_defaults(
        mtp: MTPHeadConfig,
        instance: "VLMWithMTPConfig",
    ) -> MTPHeadConfig:
        if (
            instance.base is tyro.constructors.MISSING_NONPROP
            or instance.base.language_model is tyro.constructors.MISSING_NONPROP
        ):
            return mtp

        transformer = instance.base.language_model.transformer
        if isinstance(transformer.residual, GatedResidualConfig):
            raise ValueError(
                "Native VLM MTP does not support gated residuals; "
                "for Qwen3.8, select the Qwen3.8 MTP configuration"
            )
        block: TransformerBlockConfigBase[TransformerBlockBase]
        if isinstance(transformer, UniformBlockTransformerConfigBase):
            block = attrs.evolve(transformer.block, residual=StandardResidualConfig())
        elif isinstance(transformer, HybridBlockTransformerConfigBase):
            block = attrs.evolve(
                transformer.full_attention_block, residual=StandardResidualConfig()
            )
        else:
            block = mtp.block
        mtp = replace_if_missing(
            mtp,
            block=block,
            norm=transformer.norm,
            load_balancing_loss=transformer.load_balancing_loss,
            z_loss=(
                block.z_loss
                if isinstance(block, SparseTransformerBlockConfigBase)
                else None
            ),
        )
        return attrs.evolve(
            mtp,
            block=attrs.evolve(
                mtp.block,
                initialization=attrs.evolve(
                    mtp.block.initialization,
                    output_std=block.initialization.output_std,
                ),
            ),
        )

    mtp: MTPHeadConfig = attrs.field(
        factory=MTPHeadConfig,
        converter=attrs.Converter(_fill_mtp_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


class VLMWithMTP(ModelWithMTPBase[VLMBatch, LanguageModelCompileConfig]):
    base: VLM

    def __init__(
        self, config: ModelWithMTPHeadConfigBase[VLMBatch, LanguageModelCompileConfig]
    ):
        super().__init__(config=config)

    def build_hf_config_dict(
        self,
        *,
        dtype: str | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
    ) -> dict[str, Any]:
        config = super().build_hf_config_dict(
            dtype=dtype, bos_token_id=bos_token_id, eos_token_id=eos_token_id
        )
        for key in ("mtp_num_hidden_layers", "mtp_use_dedicated_embeddings"):
            if key in config:
                config["text_config"][key] = config.pop(key)
        return config

    def fsdp_shard(self, config: FSDPConfig, parallel_dims: ParallelDims) -> None:
        # TODO(glikin): optimizations
        # - reshard_after_forward arguments
        # - Explicit backward prefetching for EP (like in LanguageModel.fsdp_init)
        # - maybe shard MTP transformer layer and MTP fc&ln layers together
        fsdp_mesh = parallel_dims.meshes["fsdp"]
        self.base._vision_input_dtype = config.mp_policy.get_mp_policy().param_dtype
        config.fully_shard(
            [self.base.vision_encoder, self.base.adapter],
            mesh=fsdp_mesh,
            reshard_after_forward=config.reshard_after_forward,
        )
        self.base.language_model.transformer.fsdp_shard_tok_embeddings_and_blocks(
            config=config, parallel_dims=parallel_dims
        )
        output_modules = (
            self.base.language_model.transformer.final_residual,
            self.base.language_model.transformer.norm,
        )
        config.fully_shard(
            [module for module in output_modules if module is not None],
            mesh=fsdp_mesh,
            reshard_after_forward=True,
        )
        config.fully_shard(
            self.base.language_model.output,
            mesh=fsdp_mesh,
            reshard_after_forward=True,
        )
        self.mtp.fsdp_shard(config, parallel_dims)
        config.fully_shard(self, mesh=fsdp_mesh)

        if isinstance(config, (YaFSDPConfig, FakeFSDPConfig)):
            config.set_forward_prefetch(
                self.base.vision_encoder,
                [self.base.language_model.transformer.tok_embeddings],
            )

    def fsdp_init(
        self,
        root_module: torch.nn.Module,
        config: FSDPConfig,
        parallel_dims: ParallelDims,
    ) -> None:
        super().fsdp_init(root_module, config, parallel_dims)
        if isinstance(config, (YaFSDPConfig, FakeFSDPConfig)):
            # Undoing "bw prefetch list" for output layer which was set in fsdp_init of base model
            config.set_backward_prefetch(self.base.language_model.output, [])
