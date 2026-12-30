import abc
from collections import defaultdict
from typing import (
    Any,
    Generic,
    Protocol,
    runtime_checkable,
)

import torch
import torch.nn as nn
from typing_extensions import TypeVar

from ydt_core.adapters import ModuleWithCanonicalStateDictAdapter
from ydt_core.distributed.activation_checkpointing import (
    ActivationCheckpointingConfig,
    unwrap_module,
)
from ydt_core.logging.metrics.activations import ActivationStatsMixin
from ydt_core.logging.metrics.timers import TimersMixin
from ydt_core.nn import flops

ModuleT_co = TypeVar("ModuleT_co", covariant=True)
FlopsInputT_contra = TypeVar("FlopsInputT_contra", contravariant=True, default=Any)


class ModuleConfigBase(abc.ABC, Generic[ModuleT_co, FlopsInputT_contra]):
    def flops_per_batch(
        self,
        batch: FlopsInputT_contra,
        /,
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        raise NotImplementedError(f"{type(self).__name__} has no batch FLOP formula")

    def recompute_flops_per_batch(
        self,
        batch: FlopsInputT_contra,
        /,
        config: ActivationCheckpointingConfig | None = None,
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        if config is None:
            return flops.FlopCount()
        raise NotImplementedError(
            f"{type(self).__name__} has no checkpoint FLOP formula"
        )

    @abc.abstractmethod
    def build_module(self) -> ModuleT_co: ...


@runtime_checkable
class ModuleWithResetParameters(Protocol):
    def reset_parameters(self) -> None: ...


@runtime_checkable
class ModuleWithInitWeights(Protocol):
    def init_weights(self) -> None: ...


@runtime_checkable
class ModuleWithOptimizerHook(Protocol):
    """Module that updates non-parameter state once per optimizer step."""

    def optimizer_hook_all_reduce_buffer(self) -> list[torch.Tensor]:
        """Return buffers to batch-all_reduce before :meth:`on_optimizer_post_step`."""
        ...

    def on_optimizer_post_step(self) -> None:
        """Update module state after optional batched all_reduce."""
        ...


def register_optimizer_step_post_hooks(
    optimizer: torch.optim.Optimizer,
    model: nn.Module,
    *,
    process_group: torch.distributed.ProcessGroup | None = None,
) -> None:
    """Attach a post-step hook for :class:`ModuleWithOptimizerHook` submodules.

    1. Collect buffers via :meth:`optimizer_hook_all_reduce_buffer` (grouped by
       shape) and issue one ``all_reduce`` per shape group on ``process_group``.
    2. Call :meth:`on_optimizer_post_step` on every hooked module.

      No-op when the model contains no such modules.
    """
    modules = [
        module
        for module in model.modules()
        if isinstance(module, ModuleWithOptimizerHook)
    ]
    if not modules:
        return

    def _hook(
        _optimizer: torch.optim.Optimizer,
        _args: tuple[Any, ...],
        _kwargs: dict[str, Any],
    ) -> None:
        if process_group is not None:
            buffers: list[torch.Tensor] = []
            for module in modules:
                buffers.extend(module.optimizer_hook_all_reduce_buffer())
            buffers_by_shape: dict[tuple[int, ...], list[torch.Tensor]] = defaultdict(
                list
            )
            for buffer in buffers:
                buffers_by_shape[tuple(buffer.shape)].append(buffer)
            for buffers in buffers_by_shape.values():
                stacked = torch.stack(buffers, dim=0)
                torch.distributed.all_reduce(
                    stacked,
                    op=torch.distributed.ReduceOp.SUM,
                    group=process_group,
                )
                with torch.no_grad():
                    for i, buffer in enumerate(buffers):
                        buffer.copy_(stacked[i])

        for module in modules:
            module.on_optimizer_post_step()

    optimizer.register_step_post_hook(_hook)


class ModuleBase(
    TimersMixin,
    ActivationStatsMixin,
    nn.Module,
    ModuleWithInitWeights,
    ModuleWithResetParameters,
    ModuleWithCanonicalStateDictAdapter,
):
    """Defines the interface for a module class."""

    def reset_parameters(self) -> None:
        if next(self.parameters(recurse=False), None) is not None:
            raise RuntimeError(
                f"Module {self} has parameters but does not define reset_parameters."
            )

    def init_weights(self) -> None:
        """Initialize model weights.

        [Note: On ``init_weights`` vs. ``reset_parameters``].

        Modules may define ``reset_parameters`` to initialize parameter values.
        ``reset_parameters`` is meant to only initialize directly owned
        parameters/buffers, not those of their child modules, and it can be
        used to give the initial values for these tensors.
        Separately, users may want custom initialization for their modules,
        different from that in ``reset_parameters``. For this, we define
        ``init_weights``. The root calls it once after materialization, and
        each child subtree is initialized exactly once.
        """
        for child in self.children():
            if isinstance(child := unwrap_module(child), ModuleWithInitWeights):
                child.init_weights()
            elif next(child.children(), None) is not None:
                raise RuntimeError(
                    f"Module {child} has child modules but does not define init_weights."
                )
            elif isinstance(child := unwrap_module(child), ModuleWithResetParameters):
                child.reset_parameters()
            elif next(child.parameters(recurse=False), None) is not None:
                raise RuntimeError(
                    f"Module {child} has parameters but does not define reset_parameters."
                )
        self.reset_parameters()

    def warm_up_buffers(self, *, max_position_idx: int | None = None) -> None: ...
