import re

import attrs
import torch
import torch.nn as nn

from ydt_core.experimental.optim.optimizers2d.muon import FastMuonConfig
from ydt_core.experimental.optim.optimizers2d.muon.config import MuonConfig
from ydt_core.experimental.optim.optimizers2d.pipeline_base import (
    DistributedAllToAllOptimizer,
)

from .adam import AdamConfig
from .adamw import AdamWConfig
from .adan import AdanConfig
from .sgd import SGDConfig

_PAIR_SIZE = 2

SecondaryOptimizerConfig = AdamConfig | AdamWConfig | AdanConfig | SGDConfig
AnyPairedOptimizerConfig = SecondaryOptimizerConfig | MuonConfig | FastMuonConfig


@attrs.define(slots=False)
class PairedOptimizerConfig:
    first: AnyPairedOptimizerConfig
    second: AnyPairedOptimizerConfig

    def _resolve_regex(self) -> str:
        assert hasattr(self.first, "param_name_regex"), (
            f"{type(self.first).__name__} must have param_name_regex"
        )
        assert not hasattr(self.second, "param_name_regex"), (
            f"{type(self.second).__name__} must not have param_name_regex"
        )
        return str(self.first.param_name_regex)

    def build_optimizers(
        self,
        model: nn.Module,
        *,
        process_group: torch.distributed.ProcessGroup | None = None,
    ) -> list[torch.optim.Optimizer]:
        regex = self._resolve_regex()
        pattern = re.compile(regex)
        first_params: list[nn.Parameter] = []
        second_params: list[nn.Parameter] = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if pattern.search(name):
                first_params.append(param)
            else:
                second_params.append(param)
        if not first_params:
            raise ValueError(
                "Paired optimizer: no trainable parameters matched "
                f"param regex={regex!r}."
            )
        if not second_params:
            raise ValueError(
                "Paired optimizer: all trainable parameters matched the first "
                "regex; nothing left for the second optimizer."
            )
        first_opt = self.first.build_optimizer_for_params(
            model, list(first_params), process_group=process_group
        )
        second_opt = self.second.build_optimizer_for_params(model, list(second_params))
        return self._validate([first_opt, second_opt])

    @staticmethod
    def _validate(
        optimizers: list[torch.optim.Optimizer],
    ) -> list[torch.optim.Optimizer]:
        if len(optimizers) != _PAIR_SIZE:
            raise ValueError(
                f"PairedOptimizerConfig expects exactly 2 optimizers, got {len(optimizers)}."
            )
        assert isinstance(optimizers[0], DistributedAllToAllOptimizer), (
            f"First optimizer must be DistributedAllToAllOptimizer, got {type(optimizers[0]).__name__}"
        )
        assert not isinstance(optimizers[1], DistributedAllToAllOptimizer), (
            f"Second optimizer must not be DistributedAllToAllOptimizer, got {type(optimizers[1]).__name__}"
        )
        return optimizers
