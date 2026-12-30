from typing import cast

import attrs

from ydt_core.model.lm import LMTrainModelConfig, MTPLMTrainModelConfig
from ydt_core.nn.modules.block import SparseTransformerBlockConfigBase
from ydt_core.nn.modules.moe.router import ZLossConfig
from ydt_core.nn.modules.mtp import MTPHeadConfigBase
from ydt_core.nn.modules.transformer import Transformer, TransformerConfigBase


def patch_load_balancing_loss_config[
    ModelConfigT: LMTrainModelConfig | MTPLMTrainModelConfig
](
    model_config: ModelConfigT, coef: float | None = None, macro: bool | None = None
) -> ModelConfigT:
    base = (
        model_config.base.base
        if isinstance(model_config, MTPLMTrainModelConfig)
        else model_config.base
    )
    assert base.transformer.load_balancing_loss is not None
    base = attrs.evolve(
        base,
        transformer=attrs.evolve(
            base.transformer,
            load_balancing_loss=attrs.evolve(
                base.transformer.load_balancing_loss,
                **({"macro": macro} if macro is not None else {}),
                **({"coef": coef} if coef is not None else {}),  # type: ignore[arg-type]
            ),
        ),
    )
    if isinstance(model_config, MTPLMTrainModelConfig):
        mtp = model_config.base.mtp
        assert mtp.load_balancing_loss is not None
        mtp = attrs.evolve(
            mtp,
            load_balancing_loss=attrs.evolve(
                mtp.load_balancing_loss,
                **({"macro": macro} if macro is not None else {}),
                **({"coef": coef} if coef is not None else {}),  # type: ignore[arg-type]
            ),
        )
    return cast(
        "ModelConfigT",
        (
            attrs.evolve(
                model_config, base=attrs.evolve(model_config.base, base=base, mtp=mtp)
            )
            if isinstance(model_config, MTPLMTrainModelConfig)
            else attrs.evolve(model_config, base=base)
        ),
    )


def _patch_transformer_z_loss[TransformerConfigT: TransformerConfigBase[Transformer]](
    transformer: TransformerConfigT,
    z_loss: ZLossConfig,
) -> TransformerConfigT:
    changes: dict[str, object] = {"z_loss": z_loss}
    for field in attrs.fields(type(transformer)):
        block = getattr(transformer, field.name)
        if isinstance(block, SparseTransformerBlockConfigBase):
            changes[field.name] = attrs.evolve(block, z_loss=z_loss)
    return attrs.evolve(transformer, **changes)  # type: ignore[arg-type]


def _patch_mtp_z_loss[MTPConfigT: MTPHeadConfigBase](
    mtp: MTPConfigT, z_loss: ZLossConfig
) -> MTPConfigT:
    assert isinstance(mtp.block, SparseTransformerBlockConfigBase)
    return attrs.evolve(
        mtp,
        block=attrs.evolve(mtp.block, z_loss=z_loss),
        z_loss=z_loss,
    )


def patch_z_loss_config[ModelConfigT: LMTrainModelConfig | MTPLMTrainModelConfig](
    model_config: ModelConfigT, coef: float | None = None
) -> ModelConfigT:
    base = (
        model_config.base.base
        if isinstance(model_config, MTPLMTrainModelConfig)
        else model_config.base
    )
    assert base.transformer.z_loss is not None
    z_loss = attrs.evolve(
        base.transformer.z_loss,
        **({"coef": coef} if coef is not None else {}),
    )
    base = attrs.evolve(
        base,
        transformer=_patch_transformer_z_loss(base.transformer, z_loss),
    )
    if isinstance(model_config, MTPLMTrainModelConfig):
        mtp = model_config.base.mtp
        assert mtp.z_loss is not None
        mtp_z_loss = attrs.evolve(
            mtp.z_loss,
            **({"coef": coef} if coef is not None else {}),
        )
        mtp = _patch_mtp_z_loss(mtp, mtp_z_loss)
    return cast(
        "ModelConfigT",
        (
            attrs.evolve(
                model_config, base=attrs.evolve(model_config.base, base=base, mtp=mtp)
            )
            if isinstance(model_config, MTPLMTrainModelConfig)
            else attrs.evolve(model_config, base=base)
        ),
    )
