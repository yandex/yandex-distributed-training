from collections.abc import Iterable
from typing import ClassVar

import attrs
import torch
from torch import nn

from ydt_core.adapters import ModuleWithHFStateDictAdapter
from ydt_core.experimental.optim.optimizers2d.param import Optimizer2DParam
from ydt_core.hf_format import HFFormat
from ydt_core.nn.modules import ModuleBase
from ydt_core.nn.modules.norm import RMSNormConfig

from .adapter_base import VisionAdapterConfigBase


@attrs.define(slots=False)
class MistralMultiModalProjectorConfig(
    VisionAdapterConfigBase["MistralMultiModalProjector"]
):
    type: ClassVar = "MistralProjector"
    hidden_size: int = 1024
    output_hidden_size: int = 4096
    spatial_merge_size: int = 2
    norm_eps: float = 1e-6

    def build_module(self) -> "MistralMultiModalProjector":
        return MistralMultiModalProjector(self)

    @property
    def projection_dims(self) -> tuple[int, ...]:
        merged = self.hidden_size * self.spatial_merge_size**2
        return (
            merged,
            self.hidden_size,
            self.output_hidden_size,
            self.output_hidden_size,
        )


class MistralMultiModalProjector(ModuleBase, ModuleWithHFStateDictAdapter):
    def __init__(self, config: MistralMultiModalProjectorConfig):
        super().__init__()
        self.config = config
        self.norm = RMSNormConfig(
            dim=config.hidden_size, eps=config.norm_eps
        ).build_module()
        self.merging_layer = nn.Linear(
            config.hidden_size * config.spatial_merge_size**2,
            config.hidden_size,
            bias=False,
        )
        self.linear_1 = nn.Linear(
            config.hidden_size, config.output_hidden_size, bias=False
        )
        self.linear_2 = nn.Linear(
            config.output_hidden_size, config.output_hidden_size, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        # PatchSplitter groups neighbours with channels last; HF unfold puts
        # channels before the neighbours within each merged patch.
        x = (
            x.reshape(-1, self.config.spatial_merge_size**2, self.config.hidden_size)
            .transpose(1, 2)
            .reshape(-1, self.config.hidden_size * self.config.spatial_merge_size**2)
        )
        x = self.merging_layer(x)
        return self.linear_2(torch.nn.functional.gelu(self.linear_1(x)))

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, torch.Tensor]:
        return {
            key.removeprefix("patch_merger."): value
            for key, value in state_dict.items()
            if key in self.hf_fqns(hf_format=hf_format)
        }

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, torch.Tensor]:
        return {
            (f"patch_merger.{key}" if key.startswith("merging_layer.") else key): value
            for key, value in state_dict.items()
        }

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> Iterable[str]:
        return (
            "norm.weight",
            "patch_merger.merging_layer.weight",
            "linear_1.weight",
            "linear_2.weight",
        )

    def transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, Optimizer2DParam]:
        raise NotImplementedError("Mistral projector does not support Optimizer2D")

    def reverse_transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        raise NotImplementedError("Mistral projector does not support Optimizer2D")
