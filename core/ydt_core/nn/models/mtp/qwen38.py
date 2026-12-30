# flake8: noqa: F722, RUF100
from collections.abc import Sequence
from typing import Any, ClassVar, Literal

import attrs
import tyro

from ydt_core.hf_format import HFFormat
from ydt_core.nn import flops
from ydt_core.nn.models.qwen38 import (
    Qwen38QSALanguageModelConfig,
    Qwen38QSATransformerBlockConfig,
    Qwen38QSATransformerConfig,
)
from ydt_core.nn.modules import replace_if_missing
from ydt_core.nn.modules.attention.sparse_attention.gqsa import (
    GroupedQuerySparseAttentionConfig,
)
from ydt_core.nn.modules.mtp import (
    MTPHeadConfigBase,
    MultiStreamMTPAdapter,
    MultiStreamMTPAdapterConfig,
)
from ydt_core.nn.modules.residual.gated import GatedResidualConfig

from ._base import LanguageModelWithMTPConfigBase


@attrs.define(slots=False)
class Qwen38MTPHeadConfig(MTPHeadConfigBase):
    requires_residual_state: ClassVar[bool] = True
    norm: None = attrs.field(default=None, init=False)
    block: Qwen38QSATransformerBlockConfig = attrs.field(
        default=tyro.constructors.MISSING_NONPROP
    )

    @block.validator
    def _validate_block(
        self,
        _: "attrs.Attribute[Qwen38QSATransformerBlockConfig]",
        block: Qwen38QSATransformerBlockConfig,
    ) -> None:
        if block is tyro.constructors.MISSING_NONPROP:
            return
        if not isinstance(block.residual, GatedResidualConfig):
            raise TypeError("Qwen3.8 MTP requires gated residuals")
        if not isinstance(block.attention, GroupedQuerySparseAttentionConfig):
            raise TypeError("Qwen3.8 MTP requires QSA attention")
        if block.engram is not None:
            raise ValueError("Qwen3.8 MTP does not use PLE")

    def with_transformer_defaults(
        self, transformer: Qwen38QSATransformerConfig
    ) -> "Qwen38MTPHeadConfig":
        if not isinstance(transformer.residual, GatedResidualConfig):
            raise TypeError(
                "Qwen3.8 MTP requires gated residuals in the base transformer"
            )
        block = transformer.full_attention_block
        result = replace_if_missing(
            self,
            block=attrs.evolve(block, engram=None),
            load_balancing_loss=transformer.load_balancing_loss,
            z_loss=(
                block.z_loss
                if self.block is tyro.constructors.MISSING_NONPROP
                else self.block.z_loss
            ),
        )
        assert isinstance(result.block.residual, GatedResidualConfig)
        if (
            result.block.dim != transformer.dim
            or result.block.residual.num_streams != transformer.residual.num_streams
        ):
            raise ValueError("Qwen3.8 MTP dimensions must match the base transformer")
        return result

    def __attrs_post_init__(self) -> None:
        if self.block is tyro.constructors.MISSING_NONPROP:
            return
        if self.z_loss is tyro.constructors.MISSING_NONPROP:
            self.z_loss = self.block.z_loss
        elif self.z_loss != self.block.z_loss:
            self.block = attrs.evolve(self.block, z_loss=self.z_loss)

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        residual = self.block.residual
        assert isinstance(residual, GatedResidualConfig)
        self.block.validate_z_loss_attachment(self.z_loss)
        return (
            MultiStreamMTPAdapterConfig(
                dim=self.block.dim, num_streams=residual.num_streams
            ).flops_per_batch(sequence_lengths, precision=precision)
            + self.block.flops_per_batch(sequence_lengths, precision=precision)
            + residual.flops_per_batch(
                sequence_lengths,
                dim=self.block.dim,
                num_sublayers=2,
                precision=precision,
            )
        )

    def build_adapter(self) -> MultiStreamMTPAdapter:
        residual = self.block.residual
        assert isinstance(residual, GatedResidualConfig)
        return MultiStreamMTPAdapterConfig(
            dim=self.block.dim,
            num_streams=residual.num_streams,
            eps=residual.rms_norm_eps,
        ).build_module()

    def hf_block_format(self, hf_format: HFFormat) -> HFFormat:
        return hf_format

    def update_hf_config(self, config: dict[str, Any]) -> None:
        attention = self.block.attention
        assert isinstance(attention, GroupedQuerySparseAttentionConfig)
        assert attention.rope is not None
        config.get("text_config", config).update(
            mtp_num_hidden_layers=1,
            mtp_use_dedicated_embeddings=False,
            mtp={
                "hybrid": True,
                "layer_types": ["full_attention"],
                "mtp_use_hidden_state_from_layer": None,
                "num_hidden_layers": 1,
                "rope_theta": attention.rope.theta,
            },
        )


@attrs.define(slots=False)
class Qwen38LMWithMTPConfig(LanguageModelWithMTPConfigBase):
    type: ClassVar[str] = "Qwen3.8"
    transformer_output_after_norm: Literal[False] = attrs.field(
        default=False, validator=attrs.validators.in_((False,))
    )

    @staticmethod
    def _fill_mtp_defaults(
        mtp: Qwen38MTPHeadConfig, instance: "Qwen38LMWithMTPConfig"
    ) -> Qwen38MTPHeadConfig:
        if instance.base is tyro.constructors.MISSING_NONPROP:
            return mtp
        if not isinstance(instance.base, Qwen38QSALanguageModelConfig):
            raise TypeError("Qwen3.8 MTP requires a Qwen3.8 base model")
        return mtp.with_transformer_defaults(instance.base.transformer)

    mtp: Qwen38MTPHeadConfig = attrs.field(
        factory=Qwen38MTPHeadConfig,
        converter=attrs.Converter(_fill_mtp_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
