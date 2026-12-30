from typing import ClassVar, Literal

import attrs
import tyro

from ydt_core.nn.models.mtp.qwen38 import Qwen38MTPHeadConfig
from ydt_core.nn.models.vlm.mtp._base import VLMWithMTPConfigBase
from ydt_core.nn.models.vlm.qwen38 import Qwen38VLMConfig


@attrs.define(slots=False)
class Qwen38VLMWithMTPConfig(VLMWithMTPConfigBase):
    type: ClassVar[str] = "Qwen3.8"
    transformer_output_after_norm: Literal[False] = attrs.field(
        default=False, validator=attrs.validators.in_((False,))
    )

    @staticmethod
    def _fill_mtp_defaults(
        mtp: Qwen38MTPHeadConfig, instance: "Qwen38VLMWithMTPConfig"
    ) -> Qwen38MTPHeadConfig:
        if instance.base is tyro.constructors.MISSING_NONPROP:
            return mtp
        if not isinstance(instance.base, Qwen38VLMConfig):
            raise TypeError("Qwen3.8 MTP requires a Qwen3.8 VLM base model")
        return mtp.with_transformer_defaults(instance.base.language_model.transformer)

    mtp: Qwen38MTPHeadConfig = attrs.field(
        factory=Qwen38MTPHeadConfig,
        converter=attrs.Converter(_fill_mtp_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
