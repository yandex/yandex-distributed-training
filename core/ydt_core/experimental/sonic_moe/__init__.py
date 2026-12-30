from typing import ClassVar

import attrs
from torch import nn

from ydt_core.fp8 import Float8Config


@attrs.define(slots=False)
class SonicMoEConfig:
    type: ClassVar = "sonic-moe"

    def apply(self, model: nn.Module, fp8: Float8Config | None = None) -> None:
        from ydt_core.nn.modules.moe import MoE  # noqa: PLC0415

        if fp8 is not None:
            from ydt_core.nn.modules.moe.experts import FP8ForwardImpl  # noqa: PLC0415

            from .sonic_moe_fp8 import apply_sonic_moe_float8  # noqa: PLC0415

            for module in model.modules():
                if isinstance(module, MoE) and isinstance(
                    module.experts.forward_impl, FP8ForwardImpl
                ):
                    apply_sonic_moe_float8(module, fp8)
            return

        from .sonic_moe_bf16 import apply_sonic_moe_bf16  # noqa: PLC0415

        for module in model.modules():
            if isinstance(module, MoE):
                apply_sonic_moe_bf16(module)
