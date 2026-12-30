from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch
    import torch.distributed as dist

    from ydt_core.distributed.yccl.p2p import YcclRecv, YcclSend
    from ydt_core.experimental.distributed.pipeline_parallel.common import GradWSpec
    from ydt_core.experimental.distributed.pipeline_parallel.fsdp._api import (
        PPFSDPOpProvider,
    )

    from .instance import ModuleInstance


@dataclass(slots=True)
class AutogradGraphContext:
    """Autograd artifacts captured during forward and consumed in backward."""

    graph_inputs: list[torch.Tensor] | tuple[torch.Tensor, ...]
    input_shapes: list[torch.Size]
    input_dtypes: list[torch.dtype]
    graph_outputs: list[torch.Tensor] | tuple[torch.Tensor, ...]
    input_is_param: list[bool] = field(default_factory=list)


@dataclass(slots=True)
class P2PContext:
    """Peer and process-group information for point-to-point communication."""

    peer_rank: int
    group: dist.ProcessGroup | None
    yccl_send: YcclSend | None = None
    yccl_recv: YcclRecv | None = None


@dataclass(slots=True)
class StageContext:
    """Per-(stage, microbatch) mutable runtime context for stage execution.

    Keyed by ``stage_id`` (unique per forward call site). The owning module
    instance is reachable via ``self.module`` once the FORWARD/FORWARD_NO_GRAD
    context-setup hook has populated it.
    """

    stage_id: str
    micro_batch_idx: int

    # Runtime communication state.
    works: list[dist.Work] = field(default_factory=list)
    send_info: P2PContext | None = None
    recv_info: P2PContext | None = None
    send_recv_info: P2PContext | None = None

    # Runtime execution state.
    module: torch.nn.Module | None = None
    aux_modules: list[torch.nn.Module] = field(default_factory=list)
    fsdp_provider: PPFSDPOpProvider | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)
    masked_loss_scale_factor: float | torch.Tensor | None = None
    loss_output_index: int | None = None

    # Forward/backward handoff state.
    graph: AutogradGraphContext | None = None
    rng_state: tuple[torch.Tensor, torch.Tensor | None] | None = None
    gradw_funcs: list[
        Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, ...]]
    ] = field(default_factory=list)
    gradw_specs: list[GradWSpec] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _FSDPBindingSlot:
    parameter_id: int
    module_instance: ModuleInstance
