from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import attrs

from ydt_core.experimental.optim.optimizers2d.optimizer2d_module import (
    Optimizer2dModule,
)

from .config import MuonConfig
from .muon import Muon
from .planning import build_plan

if TYPE_CHECKING:
    import torch.distributed as dist
    import torch.nn as nn
    from torch import Tensor

    from ydt_core.experimental.optim.optimizers2d.communication_backend import (
        DistributedAllToAllCommunicationBackend,
    )

    from .computation_unit_list import ComputationUnitList
    from .planning import Stage

__all__ = ["FastMuon", "FastMuonConfig"]


class FastMuon(Muon):
    def __init__(
        self,
        muon_params: Any,
        *,
        model: Optimizer2dModule,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        ns_eps: float = 1e-7,
        weight_decay: float = 0.0,
        communication_backend: DistributedAllToAllCommunicationBackend,
        chunks_per_moe_tensor: int = 4,
        muon_pipeline_stages: int = 4,
        use_batched_buffer_copies: bool = True,
        merge_transposed_ns_shapes: bool = True,
        overlap: bool = True,
        per_head_param_name_regex: str | None = None,
    ) -> None:
        self._chunks_per_moe_tensor = max(1, int(chunks_per_moe_tensor))
        self._muon_pipeline_stages = max(1, int(muon_pipeline_stages)) if overlap else 1
        self._use_batched_buffer_copies = bool(use_batched_buffer_copies)
        self._merge_transposed_ns_shapes = bool(merge_transposed_ns_shapes)
        super().__init__(
            muon_params,
            model=model,
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            ns_eps=ns_eps,
            weight_decay=weight_decay,
            communication_backend=communication_backend,
            overlap=overlap,
            per_head_param_name_regex=per_head_param_name_regex,
        )

    def _make_units(
        self, units: ComputationUnitList, world_size: int, ns_steps: int
    ) -> ComputationUnitList:
        return units.split_experts(
            chunks_per_tensor=self._chunks_per_moe_tensor,
            world_size=world_size,
            ns_steps=ns_steps,
        )

    def _make_groups(
        self, units: ComputationUnitList, rank: int, world_size: int
    ) -> list[Stage]:
        return build_plan(
            units.units,
            {param: layout.shard_sizes for param, layout in units.layouts.items()},
            rank=rank,
            world_size=world_size,
            balanced=True,
            n_stages=self._muon_pipeline_stages,
            use_batched_buffer_copies=self._use_batched_buffer_copies,
            merge_transposed_ns_shapes=self._merge_transposed_ns_shapes,
        )


@attrs.define
class FastMuonConfig(MuonConfig):
    """Muon with expert splitting, FLOP balancing and batched computation.

    Without overlap, all units use one exchange group. With overlap enabled,
    muon_pipeline_stages selects exchange groups, and gather,
    NS and scatter execute on three CUDA streams. Two reusable slots bound
    pipeline storage. A paired second optimizer runs after Muon completes.
    """

    type: ClassVar = "experimental-FastMuon"
    chunks_per_moe_tensor: int = 4
    muon_pipeline_stages: int = 4
    use_batched_buffer_copies: bool = True
    merge_transposed_ns_shapes: bool = True
    overlap: bool = True

    def build_main_optimizer_from_params(
        self,
        model: nn.Module,
        muon_params: list[Tensor],
        *,
        process_group: dist.ProcessGroup | None = None,
    ) -> FastMuon:
        if not muon_params:
            raise ValueError("No Muon-compatible parameters found for FastMuonConfig.")
        self.assert_model_has_transform_hooks(model)
        assert isinstance(model, Optimizer2dModule)
        return FastMuon(
            muon_params,
            model=model,
            lr=self.lr,
            momentum=self.momentum,
            nesterov=self.nesterov,
            ns_steps=self.ns_steps,
            ns_eps=self.ns_eps,
            weight_decay=self.weight_decay,
            communication_backend=self.communication_backend.build(
                model, process_group=process_group
            ),
            chunks_per_moe_tensor=self.chunks_per_moe_tensor,
            muon_pipeline_stages=self.muon_pipeline_stages,
            use_batched_buffer_copies=self.use_batched_buffer_copies,
            merge_transposed_ns_shapes=self.merge_transposed_ns_shapes,
            overlap=self.overlap,
            per_head_param_name_regex=self.per_head_param_name_regex,
        )
