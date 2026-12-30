"""Configuration for Muon optimizer."""

from typing import TYPE_CHECKING, ClassVar

import attrs
import torch.nn as nn
from torch import Tensor

if TYPE_CHECKING:
    import torch.distributed as dist

from ydt_core.experimental.optim.optimizers2d.base_config import Optimizer2DConfigBase
from ydt_core.experimental.optim.optimizers2d.optimizer2d_module import (
    Optimizer2dModule,
)

from .muon import Muon

__all__ = ["MuonConfig"]


@attrs.define(slots=False)
class MuonConfig(Optimizer2DConfigBase):
    type: ClassVar = "experimental-Muon"

    momentum: float = 0.95

    nesterov: bool = True

    ns_steps: int = 5

    ns_eps: float = 1e-7

    per_head_param_name_regex: str | None = attrs.field(default=None, kw_only=True)
    """Match declared projections by full parameter name (re.search)."""

    replicated_ns: bool = attrs.field(default=False)
    """Gather each full parameter to every rank and run NS serially on all ranks."""

    @replicated_ns.validator
    def _validate_replicated_ns(
        self, _attribute: "attrs.Attribute[bool]", value: bool
    ) -> None:
        if value and self.type != MuonConfig.type:
            raise ValueError("replicated_ns is only supported by experimental-Muon")

    def build_optimizer_for_params(
        self,
        model: nn.Module,
        params: list[Tensor],
        *,
        process_group: "dist.ProcessGroup | None" = None,
    ) -> Muon:
        return self.build_main_optimizer_from_params(
            model, params, process_group=process_group
        )

    def build_main_optimizer_from_params(
        self,
        model: nn.Module,
        muon_params: list[Tensor],
        *,
        process_group: "dist.ProcessGroup | None" = None,
    ) -> Muon:
        if not muon_params:
            raise ValueError("No Muon-compatible parameters found for MuonConfig.")
        self.assert_model_has_transform_hooks(model)
        assert isinstance(model, Optimizer2dModule), (
            "Muon requires the root model to inherit Optimizer2dModule "
            "(see LanguageModel / transformer stacks)."
        )
        return Muon(
            muon_params,
            model=model,
            lr=self.lr,
            momentum=self.momentum,
            nesterov=self.nesterov,
            ns_steps=self.ns_steps,
            ns_eps=self.ns_eps,
            weight_decay=self.weight_decay,
            replicated_ns=self.replicated_ns,
            per_head_param_name_regex=self.per_head_param_name_regex,
            communication_backend=self.communication_backend.build(
                model, process_group=process_group
            ),
        )
