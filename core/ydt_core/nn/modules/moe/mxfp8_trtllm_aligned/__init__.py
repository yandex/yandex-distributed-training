"""Routed expert implementation aligned with FlashInfer TRTLLM MXFP8."""

from typing import ClassVar

import attrs
from torch import nn


@attrs.define(slots=False)
class MXFP8TRTLLMAlignedMoEConfig:
    type: ClassVar = "mxfp8-trtllm-aligned"
    num_last_layers_in_bf16: int = attrs.field(
        default=0, validator=attrs.validators.ge(0)
    )

    def apply(self, model: nn.Module) -> None:
        from ydt_core.nn.modules.moe.experts import MoEMLP  # noqa: PLC0415
        from ydt_core.nn.modules.transformer import Transformer  # noqa: PLC0415

        from .aligned import MXFP8TRTLLMAlignedMoEImpl  # noqa: PLC0415

        # Count original transformer blocks, including dense ones. MTP lives outside
        # this stack and must not shift the boundary or inherit quantization.
        stacks = [
            module for module in model.modules() if isinstance(module, Transformer)
        ]
        if len(stacks) != 1:
            raise ValueError("MXFP8 TRTLLM expects a single language transformer")
        stack = stacks[0]
        first_bf16 = stack.config.num_layers - self.num_last_layers_in_bf16
        if first_bf16 < 0:
            raise ValueError(
                "num_last_layers_in_bf16 exceeds the number of transformer blocks"
            )
        experts = [
            module
            for index, block in stack.blocks.items()
            if int(index) < first_bf16
            for module in block.modules()
            if isinstance(module, MoEMLP)
        ]
        if not experts:
            raise ValueError("MXFP8 TRTLLM selected no routed experts")
        impls = [MXFP8TRTLLMAlignedMoEImpl(module) for module in experts]
        for module, impl in zip(experts, impls, strict=True):
            module.forward_impl = impl
