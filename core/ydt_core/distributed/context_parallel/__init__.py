import logging
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import tyro
from torch.distributed.device_mesh import DeviceMesh

from ydt_core.distributed.activation_checkpointing import unwrap_module
from ydt_core.distributed.parallel_dims import ParallelDims

logger = logging.getLogger(__name__)

__all__ = [
    "CPConfig",
    "CPModule",
]


class CPModule(nn.Module):
    cp_comm_group: torch.distributed.ProcessGroup | None
    cp_mesh: DeviceMesh | None

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.cp_mesh = None
        self.cp_comm_group = None

    def apply_cp(
        self,
        config: "CPConfig",
        cp_mesh: DeviceMesh,
        comm_group: torch.distributed.ProcessGroup | None = None,
    ) -> None:
        self.cp_mesh = cp_mesh
        self.cp_comm_group = (
            comm_group if comm_group is not None else self.cp_mesh.get_group()
        )
        for child in self.children():
            if isinstance(child := unwrap_module(child), CPModule):
                child.apply_cp(config, cp_mesh, comm_group)


@dataclass
class CPConfig:
    degree: int = tyro.MISSING
    gdn_cp_impl: Literal["ulysses", "fla"] = "ulysses"
    gqsa_cp_impl: Literal["a2a", "ulysses"] = "a2a"

    def apply(self, model: CPModule, parallel_dims: ParallelDims) -> None:
        assert parallel_dims.cp_enabled
        model.apply_cp(self, parallel_dims.meshes["cp"])
        logger.info("Applied CP to the model.")
