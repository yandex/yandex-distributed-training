import os

import attrs
import torch
import torch.nn as nn

from ydt_core.experimental.distributed.pipeline_parallel import PPConfig
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.stage_controller import (
    is_pp_meta_run,
)

from .context_parallel import CPConfig, CPModule
from .expert_parallel import EPConfig, EPModule
from .fsdp import (
    DPCPModule,
    FSDP2Config,
    FSDPConfig,
    FSDPModuleBase,
)
from .fsdp import (
    YaFSDPConfig as YaFSDPConfig,
)
from .parallel_dims import ParallelDims


@attrs.define(slots=False)
class ParallelismConfig:
    world_size: int = -1
    dp_workers: int = -1
    fsdp: FSDPConfig | None = None
    cp: CPConfig | None = None
    ep: EPConfig | None = None
    experimental_pp: PPConfig | None = None

    def __attrs_post_init__(self) -> None:
        if isinstance(self.fsdp, FSDP2Config) and self.fsdp.yccl:
            raise ValueError("YCCL is supported only with YaFSDP.")

    def apply(
        self, model: nn.Module, parallel_dims: ParallelDims, skip_init: bool = False
    ) -> None:
        if self.ep is not None and self.ep.degree > 1:
            assert isinstance(model, EPModule)
            self.ep.apply(model, parallel_dims)
        if self.fsdp is not None:
            assert isinstance(model, DPCPModule)
            mesh = parallel_dims.meshes.get("fsdp")
            if mesh is None:
                mesh = parallel_dims.global_meshes["dense"]["fsdp"]
            model.apply_dp_cp(mesh)
        if not is_pp_meta_run() and self.fsdp is not None:
            assert isinstance(model, FSDPModuleBase)
            self.fsdp.apply(model, parallel_dims, skip_init=skip_init)
        if self.cp is not None and self.cp.degree > 1:
            assert isinstance(model, CPModule)
            self.cp.apply(model, parallel_dims)

    def init(self, model: nn.Module, parallel_dims: ParallelDims) -> None:
        if not is_pp_meta_run() and self.fsdp is not None:
            assert isinstance(model, FSDPModuleBase)
            self.fsdp.init(model, parallel_dims)

    def build_parallel_dims(self, local_world_size: int | None = None) -> ParallelDims:
        actual_world_size = torch.distributed.get_world_size()
        world_size = actual_world_size if self.world_size == -1 else self.world_size
        if world_size != actual_world_size:
            raise ValueError(
                f"Actual world size {actual_world_size} doesn't match "
                f"config world size {world_size}."
            )
        if local_world_size is None:
            local_world_size = int(os.getenv("LOCAL_WORLD_SIZE", world_size))
        return ParallelDims(
            dp=-1 if self.fsdp is not None else 1,
            dp_workers=self.dp_workers,
            cp=self.cp.degree if self.cp is not None else 1,
            ep=self.ep.degree if self.ep is not None else 1,
            pp=(self.experimental_pp.degree if self.experimental_pp is not None else 1),
            world_size=world_size,
            local_world_size=local_world_size,
        )
