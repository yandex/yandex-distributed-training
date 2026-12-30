import abc
from typing import Generic, Self, TypeVar

import attrs
import tyro

from ydt_core.adapters import (
    ModuleWithCanonicalStateDictAdapter,
    ModuleWithHFStateDictAdapter,
)
from ydt_core.compile import CompileConfig, CompiledModuleBase
from ydt_core.experimental.optim.optimizers2d.optimizer2d_module import (
    Optimizer2dModule,
)
from ydt_core.nn.initialization import WeightInitConfig

from . import ModuleBase, ModuleConfigBase


@attrs.define(slots=False)
class ExpertsCompileConfig(CompileConfig):
    glu: CompileConfig | None = None


@attrs.define(slots=False)
class FeedForwardCompileConfig(CompileConfig):
    router: CompileConfig | None = None
    experts: ExpertsCompileConfig | None = None


FeedForwardModuleT_co = TypeVar(
    "FeedForwardModuleT_co", bound="FeedForwardBase", covariant=True
)


@attrs.define(slots=False)
class FeedForwardConfigBase(
    ModuleConfigBase[FeedForwardModuleT_co],
    abc.ABC,
    Generic[FeedForwardModuleT_co],  # noqa: UP046
):
    dim: int = tyro.MISSING
    bias: bool = tyro.MISSING
    initialization: WeightInitConfig = attrs.field(
        factory=WeightInitConfig,
        kw_only=True,
    )


class FeedForwardBase(
    Optimizer2dModule,
    CompiledModuleBase[FeedForwardCompileConfig],
    ModuleBase,
    ModuleWithHFStateDictAdapter,
    ModuleWithCanonicalStateDictAdapter,
):
    def __init__(self, *, config: FeedForwardConfigBase[Self]) -> None:
        super().__init__()
        self.config = config
