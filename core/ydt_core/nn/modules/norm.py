from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, ClassVar, Generic, Literal, Self, TypeVar, cast

import attrs
import cattrs
import torch
import torch.nn as nn
import tyro
from cattrs.strategies import configure_tagged_union

from ydt_core.compile import CompileConfig, CompiledModuleBase
from ydt_core.dtype import TORCH_DTYPE_MAP
from ydt_core.experimental.distributed.pipeline_parallel.common import (
    LAYER_NORM_TAG,
    RMS_NORM_TAG,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_module_factory,
)
from ydt_core.nn import flops
from ydt_core.nn.modules import ModuleBase

from . import ModuleConfigBase

NormModuleT_co = TypeVar("NormModuleT_co", bound="NormBase", covariant=True)


@attrs.define(slots=False)
class NormConfigBase(ModuleConfigBase[NormModuleT_co], Generic[NormModuleT_co]):  # noqa: UP046
    dim: int = tyro.MISSING
    eps: float = attrs.field(kw_only=True)
    zero_centered: bool = False
    preserve_dtype_params: ClassVar[tuple[str, ...]] = ("weight",)

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        return flops.FlopCount()


class NormBase(CompiledModuleBase[CompileConfig], ModuleBase):
    def __init__(self, config: NormConfigBase[Self]):
        super().__init__()
        self.config = config
        self.weight = nn.Parameter(
            torch.zeros(config.dim) if config.zero_centered else torch.ones(config.dim)
        )


@attrs.define(slots=False)
class LayerNormConfig(NormConfigBase["LayerNorm"]):
    type: ClassVar = "LayerNorm"
    bias: bool = tyro.MISSING
    preserve_dtype_params: ClassVar[tuple[str, ...]] = ("weight", "bias")

    def build_module(self) -> "LayerNorm":
        return LayerNorm(self)


@pp_module_factory(physical_resource="GPU", op_name=LAYER_NORM_TAG)
class LayerNorm(NormBase):
    config: LayerNormConfig

    def __init__(self, config: LayerNormConfig):
        super().__init__(config=config)
        if config.bias:
            self.bias = nn.Parameter(torch.zeros(config.dim))

    def reset_parameters(self) -> None:
        if self.config.zero_centered:
            torch.nn.init.zeros_(self.weight)
        else:
            torch.nn.init.ones_(self.weight)
        if self.config.bias:
            torch.nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight.float() + 1 if self.config.zero_centered else self.weight
        inputs = x.to(weight.dtype)
        bias = self.bias.to(weight.dtype) if self.config.bias else None
        return torch.nn.functional.layer_norm(
            inputs,
            normalized_shape=(self.config.dim,),
            weight=weight,
            bias=bias,
            eps=self.config.eps,
        ).type_as(x)


def apply_norm_dtype(model: nn.Module, dtype: Literal["float32"] | None) -> None:
    """Set native LayerNorm parameter dtype; forward follows the weight dtype."""
    if dtype is None:
        return
    torch_dtype = TORCH_DTYPE_MAP[dtype]
    for module in model.modules():
        if isinstance(module, LayerNorm):
            module.to(dtype=torch_dtype)


@attrs.define(slots=False)
class RMSNormConfig(NormConfigBase["RMSNorm"]):
    type: ClassVar = "RMSNorm"
    casting_mode: Literal["gemma", "llama"] = attrs.field(default="gemma", kw_only=True)

    def build_module(self) -> "RMSNorm":
        return RMSNorm(self)


def require_uniform_norm_eps(
    norms: Sequence[NormConfigBase[Any]], *, model_name: str
) -> None:
    if not norms:
        return
    reference_eps = norms[0].eps
    if any(norm.eps != reference_eps for norm in norms):
        raise ValueError(f"{model_name} requires the same eps for all norms")


class RMSNormImplBase(ABC):
    def __init__(self, config: "RMSNormConfig") -> None:
        self.config = config

    @abstractmethod
    def __call__(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor: ...


class TorchRMSNorm(RMSNormImplBase):
    def __call__(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if self.config.zero_centered:
            weight = weight.float() + 1
        if self.config.casting_mode == "llama":
            normalized = torch.nn.functional.rms_norm(
                x.float(), (self.config.dim,), eps=self.config.eps
            ).type_as(x)
            return (normalized * weight).type_as(x)
        return torch.nn.functional.rms_norm(
            x.float() if self.config.zero_centered else x,
            normalized_shape=(self.config.dim,),
            weight=weight,
            eps=self.config.eps,
        ).type_as(x)


class LigerRMSNorm(RMSNormImplBase):
    def __init__(self, config: "RMSNormConfig") -> None:
        super().__init__(config)
        try:
            from liger_kernel.ops.rms_norm import (  # noqa: PLC0415
                LigerRMSNormFunction,
            )
        except ModuleNotFoundError as error:
            if error.name != "liger_kernel":
                raise
            raise ModuleNotFoundError(
                "LigerRMSNorm requires the `liger_kernel` module."
            ) from error
        self._function = LigerRMSNormFunction

    def __call__(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return cast(
            "torch.Tensor",
            self._function.apply(
                x,
                weight,
                self.config.eps,
                1.0 if self.config.zero_centered else 0.0,
                self.config.casting_mode,
            ),
        )


@pp_module_factory(physical_resource="GPU", op_name=RMS_NORM_TAG)
class RMSNorm(NormBase):
    config: RMSNormConfig

    def __init__(self, config: RMSNormConfig):
        super().__init__(config=config)
        self.impl: RMSNormImplBase = TorchRMSNorm(config)

    def reset_parameters(self) -> None:
        if self.config.zero_centered:
            torch.nn.init.zeros_(self.weight)
        else:
            torch.nn.init.ones_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.impl(x, self.weight)


@attrs.define(slots=False)
class GroupedRMSNormConfig(ModuleConfigBase["GroupedRMSNorm"]):
    """RMSNorm with dim features per branch and independent affine weights."""

    dim: int = tyro.MISSING
    eps: float = attrs.field(kw_only=True)
    zero_centered: bool = False
    num_branches: int = tyro.MISSING
    preserve_dtype_params: ClassVar[tuple[str, ...]] = ("weight",)

    def build_module(self) -> "GroupedRMSNorm":
        return GroupedRMSNorm(self)


class GroupedRMSNorm(CompiledModuleBase[CompileConfig], ModuleBase):
    def __init__(self, config: GroupedRMSNormConfig):
        super().__init__()
        self.config = config
        weight_shape = (
            (config.num_branches, config.dim)
            if config.num_branches > 1
            else (config.dim,)
        )
        self.weight = nn.Parameter(torch.empty(weight_shape))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.config.zero_centered:
            nn.init.zeros_(self.weight)
        else:
            nn.init.ones_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        grouped = torch.unflatten(
            x.float(), -1, (self.config.num_branches, self.config.dim)
        )
        normalized = grouped * torch.rsqrt(
            grouped.pow(2).mean(-1, keepdim=True) + self.config.eps
        )
        scale = self.weight.float()
        if self.config.zero_centered:
            scale = scale + 1
        return (normalized * scale).flatten(-2).type_as(x)


type NormConfigRegistry = LayerNormConfig | RMSNormConfig

configure_tagged_union(
    NormConfigRegistry,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
)


@cattrs.global_converter.register_structure_hook
def optional_norm_config_registry_structure_hook(
    val: dict[str, Any] | None, _: Any
) -> NormConfigRegistry | None:
    return None if val is None else cattrs.structure(val, NormConfigRegistry)  # type: ignore[arg-type]


@cattrs.global_converter.register_unstructure_hook
def optional_norm_config_registry_unstructure_hook(
    val: NormConfigRegistry | None,
) -> dict[str, Any] | None:
    return None if val is None else cattrs.unstructure(val, NormConfigRegistry)
