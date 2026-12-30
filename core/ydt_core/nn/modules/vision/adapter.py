# flake8: noqa: F722
from typing import ClassVar, Literal

import attrs
import cattrs
import torch
import torch.nn as nn
import tyro
from beartype import beartype
from cattrs.strategies import configure_tagged_union
from jaxtyping import Float

from ydt_core.conversion import (
    Combine,
    Conversion,
    HFConversionContext,
    HFConversionMixin,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_module_factory,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.stage_controller import (
    annotate_dynamic_tensor,
)
from ydt_core.experimental.optim.optimizers2d.optimizer2d_module import (
    Optimizer2dModule,
)
from ydt_core.experimental.optim.optimizers2d.param import Optimizer2DParam
from ydt_core.jaxtyping import jaxtyped
from ydt_core.nn.modules import ModuleBase

from .adapter_base import VisionAdapterConfigBase
from .mistral_projector import MistralMultiModalProjectorConfig


class MLP(HFConversionMixin, ModuleBase):
    def __init__(
        self,
        hidden_dims: list[int],
        act_layer: type[nn.Module] = nn.GELU,
    ):
        super().__init__()

        layers: list[nn.Module] = []
        for i in range(len(hidden_dims) - 1):
            if i > 0:
                layers.append(act_layer())
            layers.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))

        self.mlp = nn.Sequential(*layers)

    def init_weights(self) -> None:
        for module in self.mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = annotate_dynamic_tensor(self.mlp(x), dynamic_group_name="adapter")
        return x

    def hf_conversion(self, ctx: HFConversionContext) -> Conversion:
        layers = ctx.child_ctx("mlp")
        return Combine(
            layers.module(self.mlp[0], "0", "linear_fc1"),
            layers.module(self.mlp[2], "2", "linear_fc2"),
        )

    def transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, Optimizer2DParam]:
        result: dict[str, Optimizer2DParam] = {}
        for name, layer in self.mlp.named_children():
            if not isinstance(layer, nn.Linear):
                continue
            prefix = f"mlp.{name}."
            layer_sd = {
                key.removeprefix(prefix): value
                for key, value in state_dict.items()
                if key.startswith(prefix)
            }
            if layer_sd:
                result.update(
                    {f"{prefix}{k}": Optimizer2DParam(v) for k, v in layer_sd.items()}
                )
        return result

    def reverse_transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        return state_dict


@attrs.define(slots=False)
class ConcatMLPConfig(VisionAdapterConfigBase["ConcatMLP"]):
    type: ClassVar = "ConcatMLP"
    hidden_size: int = tyro.MISSING
    output_hidden_size: int = tyro.MISSING
    act_layer: Literal["GELU", "ReLU"] = "GELU"
    spatial_merge_size: int = 2

    def build_module(self) -> "ConcatMLP":
        return ConcatMLP(self)

    @property
    def projection_dims(self) -> tuple[int, ...]:
        merged = self.hidden_size * self.spatial_merge_size**2
        return merged, self.output_hidden_size, self.output_hidden_size


@pp_module_factory(physical_resource="GPU")
class ConcatMLP(
    Optimizer2dModule,
    ModuleBase,
    HFConversionMixin,
):
    def __init__(self, config: ConcatMLPConfig):
        super().__init__()
        self.config = config
        act_layer_cls = nn.GELU if config.act_layer == "GELU" else nn.ReLU
        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)

        self.mlp = MLP(
            hidden_dims=list(config.projection_dims),
            act_layer=act_layer_cls,
        )

    @jaxtyped(typechecker=beartype)
    def forward(
        self, x: Float[torch.Tensor, "n d"]
    ) -> Float[torch.Tensor, "b {self.config.output_hidden_size}"]:
        x = self.mlp(x.view(-1, self.hidden_size))
        return x

    def hf_conversion(self, ctx: HFConversionContext) -> Conversion:
        return ctx.module(self.mlp, "mlp", "")

    def transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, Optimizer2DParam]:
        prefix = "mlp."
        mlp_sd = {
            key.removeprefix(prefix): value
            for key, value in state_dict.items()
            if key.startswith(prefix)
        }
        return {f"{prefix}{k}": v for k, v in self.mlp.transform_2d(mlp_sd).items()}

    def reverse_transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        prefix = "mlp."
        mlp_sd = {
            key.removeprefix(prefix): value
            for key, value in state_dict.items()
            if key.startswith(prefix)
        }
        return {
            f"{prefix}{k}": v for k, v in self.mlp.reverse_transform_2d(mlp_sd).items()
        }


@attrs.define(slots=False)
class PatchMergerConfig(VisionAdapterConfigBase["PatchMerger"]):
    type: ClassVar = "PatchMerger"
    hidden_size: int = tyro.MISSING
    output_hidden_size: int = tyro.MISSING
    act_layer: Literal["GELU", "ReLU"] = "GELU"
    spatial_merge_size: int = 2

    def build_module(self) -> "PatchMerger":
        return PatchMerger(self)

    @property
    def projection_dims(self) -> tuple[int, ...]:
        merged = self.hidden_size * self.spatial_merge_size**2
        return merged, merged, self.output_hidden_size


@pp_module_factory(physical_resource="GPU")
class PatchMerger(
    Optimizer2dModule,
    ModuleBase,
    HFConversionMixin,
):
    def __init__(self, config: PatchMergerConfig) -> None:
        super().__init__()
        self.config = config
        act_layer_cls = nn.GELU if config.act_layer == "GELU" else nn.ReLU

        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        self.norm = nn.LayerNorm(config.hidden_size, eps=1e-6)

        self.mlp = MLP(
            hidden_dims=list(config.projection_dims),
            act_layer=act_layer_cls,
        )

    @jaxtyped(typechecker=beartype)
    def forward(
        self, x: Float[torch.Tensor, "n d"]
    ) -> Float[torch.Tensor, "b {self.config.output_hidden_size}"]:
        x = self.norm(x.to(self.norm.weight.dtype)).to(x.dtype)
        x = self.mlp(x.view(-1, self.hidden_size))
        return x

    def hf_conversion(self, ctx: HFConversionContext) -> Conversion:
        return Combine(ctx.module(self.norm, "norm"), ctx.module(self.mlp, "mlp", ""))

    def transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, Optimizer2DParam]:
        prefix = "mlp."
        mlp_sd = {
            key.removeprefix(prefix): value
            for key, value in state_dict.items()
            if key.startswith(prefix)
        }
        return {f"{prefix}{k}": v for k, v in self.mlp.transform_2d(mlp_sd).items()}

    def reverse_transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        prefix = "mlp."
        mlp_sd = {
            key.removeprefix(prefix): value
            for key, value in state_dict.items()
            if key.startswith(prefix)
        }
        return {
            f"{prefix}{k}": v for k, v in self.mlp.reverse_transform_2d(mlp_sd).items()
        }


type AdapterConfigRegistry = (
    ConcatMLPConfig | PatchMergerConfig | MistralMultiModalProjectorConfig
)

configure_tagged_union(
    AdapterConfigRegistry,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
)
