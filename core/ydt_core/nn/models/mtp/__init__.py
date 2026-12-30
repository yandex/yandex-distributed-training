from typing import ClassVar, Literal

import attrs
import cattrs
import tyro
from cattrs.strategies import configure_tagged_union

from ydt_core.nn.models.glm4_moe import GLM4MoETransformerConfig
from ydt_core.nn.modules import replace_if_missing
from ydt_core.nn.modules.mtp import MTPHeadConfig
from ydt_core.nn.modules.residual.standard import StandardResidualConfig

from ._base import (
    LanguageModelWithMTPConfig,
    ModelWithMTPBase,
    ModelWithMTPHeadConfigBase,
    MTPPred,
    roll_along_group,
)
from .qwen38 import Qwen38LMWithMTPConfig


@attrs.define(slots=False)
class QwenOSSLMWithMTPConfig(LanguageModelWithMTPConfig):
    type: ClassVar[str] = "Qwen-OSS"
    transformer_output_after_norm: Literal[True] = True


@attrs.define(slots=False)
class QwenYandexLMWithMTPConfig(LanguageModelWithMTPConfig):
    type: ClassVar[str] = "Qwen-Yandex"
    transformer_output_after_norm: Literal[False] = False


@attrs.define(slots=False)
class GLM4MoELMWithMTPConfig(LanguageModelWithMTPConfig):
    type: ClassVar[str] = "GLM-4-MoE"
    transformer_output_after_norm: Literal[False] = False

    @staticmethod
    def _fill_glm_mtp_defaults(
        mtp: MTPHeadConfig,
        instance: "GLM4MoELMWithMTPConfig",
    ) -> MTPHeadConfig:
        if instance.base is tyro.constructors.MISSING_NONPROP:
            return mtp

        transformer = instance.base.transformer
        assert isinstance(transformer, GLM4MoETransformerConfig)
        mtp = replace_if_missing(
            mtp,
            block=attrs.evolve(
                transformer.sparse_block, residual=StandardResidualConfig()
            ),
            norm=transformer.norm,
            load_balancing_loss=transformer.load_balancing_loss,
            z_loss=transformer.sparse_block.z_loss,
        )
        return attrs.evolve(
            mtp,
            block=attrs.evolve(
                mtp.block,
                initialization=attrs.evolve(
                    mtp.block.initialization,
                    output_std=transformer.sparse_block.initialization.output_std,
                ),
            ),
        )

    mtp: MTPHeadConfig = attrs.field(
        factory=MTPHeadConfig,
        converter=attrs.Converter(_fill_glm_mtp_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


type LMWithMTPConfigRegistry = (
    LanguageModelWithMTPConfig
    | QwenOSSLMWithMTPConfig
    | QwenYandexLMWithMTPConfig
    | GLM4MoELMWithMTPConfig
    | Qwen38LMWithMTPConfig
)


configure_tagged_union(
    LMWithMTPConfigRegistry,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
    default=LanguageModelWithMTPConfig,
)


__all__ = [
    "LMWithMTPConfigRegistry",
    "LanguageModelWithMTPConfig",
    "MTPPred",
    "ModelWithMTPBase",
    "ModelWithMTPHeadConfigBase",
    "roll_along_group",
]
