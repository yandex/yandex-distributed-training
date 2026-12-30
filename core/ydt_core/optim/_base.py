import abc
import logging
from typing import Any, cast

import attrs
import torch
import torch.nn as nn
import tyro

from ydt_core.nn.modules.attention.registry import LINEAR_ATTENTION_CLASSES
from ydt_core.nn.modules.moe.experts import MoEMLP
from ydt_core.nn.modules.norm import GroupedRMSNorm, LayerNorm, RMSNorm
from ydt_core.nn.modules.residual.attention import AttentionResidualReadBase

logger = logging.getLogger(__name__)


@attrs.define(slots=False)
class OptimizerConfigBase[OptimizerT: torch.optim.Optimizer](abc.ABC):
    lr: float = tyro.MISSING
    weight_decay: float = 0.0
    no_weight_decay_for_embeddings: bool = False
    """If True, exclude nn.Embedding parameters from weight decay.

    This is useful for models with large vocabularies where embedding weights
    receive sparse updates. Weight decay would penalize all embeddings uniformly,
    including rare tokens that aren't being updated frequently.
    """

    weight_decay_all_parameters: bool = attrs.field(default=False, kw_only=True)
    """Apply weight decay to bias and norm parameters too, matching FSDP AdamW."""

    @abc.abstractmethod
    def _build_optimizer_from_param_groups(
        self, param_groups: list[dict[str, Any]]
    ) -> OptimizerT: ...

    def _collect_no_decay_params(self, model: nn.Module) -> list[nn.Parameter]:
        if self.weight_decay_all_parameters:
            return []
        no_decay_params: list[nn.Parameter] = []
        for module in model.modules():
            if isinstance(module, nn.Linear) and module.bias is not None:
                no_decay_params.append(module.bias)
            elif isinstance(module, MoEMLP):
                no_decay_params.extend(
                    bias
                    for bias in (
                        module.up_proj_bias,
                        module.gate_proj_bias,
                        module.down_proj_bias,
                    )
                    if bias is not None
                )
            elif isinstance(module, LayerNorm | RMSNorm | GroupedRMSNorm):
                if not module.config.zero_centered:
                    no_decay_params.append(module.weight)
                if isinstance(module, LayerNorm) and hasattr(module, "bias"):
                    no_decay_params.append(module.bias)
            elif isinstance(module, LINEAR_ATTENTION_CLASSES):
                no_decay_params.append(module.dt_bias)
                no_decay_params.append(module.a_log_bias)
            elif (
                isinstance(module, AttentionResidualReadBase)
                and module.config.learnable_rms_norm
            ):
                no_decay_params.append(module.rms_norm_weight)
            elif (
                isinstance(module, nn.Embedding) and self.no_weight_decay_for_embeddings
            ):
                no_decay_params.append(cast("nn.Parameter", module.weight))
        return no_decay_params

    def _param_groups_for_model(
        self,
        model: nn.Module,
        *,
        allowed: set[nn.Parameter] | None = None,
    ) -> list[dict[str, Any]]:
        no_decay_params = self._collect_no_decay_params(model)

        def take(wants_weight_decay: bool) -> list[nn.Parameter]:
            out: list[nn.Parameter] = []
            for param in model.parameters():
                if not param.requires_grad:
                    continue
                if allowed is not None and param not in allowed:
                    continue
                in_nd = any(param is p for p in no_decay_params)
                if wants_weight_decay != in_nd:
                    out.append(param)
            return out

        wd_params = take(True)
        nd_params = take(False)
        groups: list[dict[str, Any]] = []
        if wd_params:
            groups.append({"params": wd_params, "weight_decay": self.weight_decay})
        if nd_params:
            groups.append({"params": nd_params, "weight_decay": 0.0})
        if not groups:
            raise ValueError("No trainable parameters matched the filter.")
        return groups

    def build_optimizer_for_params(
        self,
        model: nn.Module,
        params: list[nn.Parameter],
        *,
        process_group: torch.distributed.ProcessGroup | None = None,
    ) -> OptimizerT:
        """Build an optimizer that only updates ``params`` (must be a subset of model parameters)."""
        allowed = {p for p in params if p.requires_grad}
        if not allowed:
            raise ValueError("build_optimizer_for_params: empty parameter list.")
        logger.info(
            "Weight decay grouping for auxiliary optimizer"
            f" over {len(allowed)} trainable parameters."
        )
        return self._build_optimizer_from_param_groups(
            self._param_groups_for_model(model, allowed=allowed)
        )

    def build_optimizer(self, model: nn.Module) -> OptimizerT:
        no_decay_params = self._collect_no_decay_params(model)
        logger.info(f"Weight decay disabled for {len(no_decay_params)} params.")
        return self._build_optimizer_from_param_groups(
            self._param_groups_for_model(model, allowed=None)
        )

    def build_optimizers(
        self,
        model: nn.Module,
        *,
        process_group: torch.distributed.ProcessGroup | None = None,
    ) -> list[OptimizerT]:
        """Return optimizers for training (one entry for a single optimizer config)."""
        return [self.build_optimizer(model)]
