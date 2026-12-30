# flake8: noqa: F722
import abc
import contextlib
from collections.abc import Generator
from typing import TYPE_CHECKING, Self

import torch
import torch.nn as nn
from jaxtyping import Float

from ydt_core.adapters import (
    ModelWithCanonicalStateDictAdapter,
    ModelWithModuleFqnToIndexMapping,
)
from ydt_core.compile import CompileConfig, CompiledModuleBase
from ydt_core.data.batch import Batch
from ydt_core.distributed.activation_checkpointing import unwrap_module
from ydt_core.nn.modules import ModuleBase, ModuleConfigBase

if TYPE_CHECKING:
    from _typeshed import DataclassInstance


class ModelBase[
    BatchT: Batch,
    PredT: torch.Tensor | DataclassInstance,
    CompileConfigT: CompileConfig,
](
    CompiledModuleBase[CompileConfigT],
    ModuleBase,
    ModelWithCanonicalStateDictAdapter,
    ModelWithModuleFqnToIndexMapping,
):
    def __init__(self, *, config: ModuleConfigBase[Self]) -> None:
        super().__init__()
        self.config = config

    @abc.abstractmethod
    def forward(
        self,
        /,
        *,
        batch: BatchT,
        loss_scale_factor: float | Float[torch.Tensor, ""] | None = None,
    ) -> PredT: ...

    @contextlib.contextmanager
    def train_mode(self, enabled: bool) -> Generator[None, None, None]:
        module_to_training: dict[nn.Module, bool] = {}
        for module in self.modules():
            module_to_training[module] = module.training
            module.training = enabled
        yield
        for module, training in module_to_training.items():
            module.training = training

    @contextlib.contextmanager
    def disable_compile(self) -> Generator[None, None, None]:
        with contextlib.ExitStack() as stack:
            for module in self.modules():
                if module is self:
                    continue
                if isinstance(module := unwrap_module(module), CompiledModuleBase):
                    stack.enter_context(module.disable_compile())
            stack.enter_context(super().disable_compile())
            yield
