from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, ClassVar, Literal, cast

import attrs
import torch
from torch.distributed.tensor import DTensor

from ydt_core.distributed.fsdp_config import (
    FSDPConfigBase,
    MixedPrecisionPolicyConfigBase,
)
from ydt_core.dtype import TORCH_DTYPE_MAP
from ydt_core.fp8.fsdp_utils import WeightWithDynamicFloat8CastTensor

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from fake_fsdp import FakeFSDPConfig as RuntimeConfig
    from fake_fsdp import FakeFSDPModule, MixedPrecisionPolicy
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.fsdp._fully_shard._fsdp_common import ShardPlacementFnResult

    from ydt_core.distributed.fsdp import FSDPModuleBase
    from ydt_core.distributed.parallel_dims import ParallelDims


@dataclass(frozen=True)
class LinkProfileConfig:
    """Effective bytes/sec: NVLink per GPU, InfiniBand per port (one port per GPU)."""

    all_gather_bandwidth_bytes_per_sec: float
    reduce_scatter_bandwidth_bytes_per_sec: float
    all_gather_latency_sec: float = 0.0
    reduce_scatter_latency_sec: float = 0.0


def fp8_shard_alignment(
    parameters: Iterable[torch.nn.Parameter], shard_alignment: int = 8
) -> int:
    if type(shard_alignment) is not int or shard_alignment < 1:
        raise ValueError(f"Invalid shard_alignment: {shard_alignment}")
    for parameter in parameters:
        local = parameter._local_tensor if isinstance(parameter, DTensor) else parameter
        if isinstance(local, WeightWithDynamicFloat8CastTensor):
            shard_alignment = math.lcm(shard_alignment, local._block_size[1])
    return shard_alignment


@attrs.define(slots=False)
class FakeFSDPMixedPrecisionPolicyConfig(
    MixedPrecisionPolicyConfigBase["MixedPrecisionPolicy"]
):
    def get_mp_policy(self) -> MixedPrecisionPolicy:
        from fake_fsdp import MixedPrecisionPolicy  # noqa: PLC0415

        return MixedPrecisionPolicy(
            param_dtype=TORCH_DTYPE_MAP[self.param_dtype] if self.param_dtype else None,
            reduce_dtype=TORCH_DTYPE_MAP[self.reduce_dtype],
            cast_forward_inputs=self.cast_forward_inputs,
            all_gather_dtype_to_param_cls={
                torch.float8_e4m3fn: WeightWithDynamicFloat8CastTensor
            },
        )


@attrs.define(slots=False, kw_only=True)
class FakeFSDPConfig(FSDPConfigBase["FSDPModuleBase", "MixedPrecisionPolicy"]):
    type: ClassVar = "FakeFSDP"
    fake_fsdp_size: int
    nvlink: LinkProfileConfig
    infiniband: LinkProfileConfig
    gpus_per_host: int = 8
    seed: int = 0
    collective_backend: Literal["none", "nccl", "yccl"] = "none"
    mp_policy: FakeFSDPMixedPrecisionPolicyConfig = attrs.field(
        factory=FakeFSDPMixedPrecisionPolicyConfig
    )
    yccl: Literal[False] = False

    def __attrs_post_init__(self) -> None:
        self.runtime_config()
        if self.yccl:
            raise ValueError(
                "Use collective_backend='yccl' for tiny FakeFSDP collectives"
            )

    def runtime_config(self) -> RuntimeConfig:
        try:
            from fake_fsdp import FakeFSDPConfig as RuntimeConfig  # noqa: PLC0415
            from fake_fsdp import LinkProfile  # noqa: PLC0415
        except ModuleNotFoundError as error:
            if error.name != "fake_fsdp":
                raise
            raise ModuleNotFoundError(
                "FakeFSDP requires the optional fake-fsdp package; "
                "install the fake-fsdp extra or the local fake-fsdp package.",
                name="fake_fsdp",
            ) from error

        return RuntimeConfig(
            self.fake_fsdp_size,
            LinkProfile(**asdict(self.nvlink)),
            LinkProfile(**asdict(self.infiniband)),
            self.gpus_per_host,
            self.seed,
            collective_backend=self.collective_backend,
        )

    def runtime_config_for_mesh(
        self, mesh: DeviceMesh, physical_size: int
    ) -> RuntimeConfig:
        if physical_size % mesh.size():
            raise ValueError("FSDP subgroup size must divide the dense FSDP size")
        partitions = physical_size // mesh.size()
        if self.fake_fsdp_size % partitions:
            raise ValueError(
                "fake_fsdp_size must be divisible by model parallel partitions"
            )
        runtime = self.runtime_config()
        return replace(
            runtime,
            fake_fsdp_size=self.fake_fsdp_size // partitions,
            gpus_per_host=max(1, self.gpus_per_host // partitions),
        )

    def fully_shard(
        self,
        module: torch.nn.Module | list[torch.nn.Module],
        *,
        mesh: DeviceMesh,
        reshard_after_forward: bool | None = True,
        ignored_params: set[torch.nn.Parameter] | None = None,
        shard_placement_fn: Callable[[torch.nn.Parameter], ShardPlacementFnResult]
        | None = None,
        shard_alignment: int = 8,
    ) -> FakeFSDPModule | list[FakeFSDPModule]:
        from fake_fsdp import fully_shard  # noqa: PLC0415

        runtime = self.runtime_config_for_mesh(mesh, self._physical_fsdp_size)
        modules = module if isinstance(module, list) else [module]
        shard_alignment = fp8_shard_alignment(
            (
                parameter
                for child in modules
                for parameter in child.parameters()
                if ignored_params is None or parameter not in ignored_params
            ),
            shard_alignment,
        )
        return fully_shard(
            module,
            mesh=mesh,
            reshard_after_forward=reshard_after_forward,
            mp_policy=self.mp_policy.get_mp_policy(),
            ignored_params=ignored_params,
            shard_alignment=shard_alignment,
            fake_config=runtime,
        )

    def apply(
        self,
        model: FSDPModuleBase,
        parallel_dims: ParallelDims,
        skip_init: bool = False,
    ) -> None:
        from ydt_core.distributed.fsdp import FSDPModule  # noqa: PLC0415

        self.validate_mixed_precision(model)
        self._physical_fsdp_size = parallel_dims.fsdp
        parallel_dims.meshes.setdefault(
            "fsdp", parallel_dims.global_meshes["dense"]["fsdp"]
        )
        for name in ("embp", "embfsdp"):
            parallel_dims.meshes.setdefault(
                name, parallel_dims.global_meshes["embedding"][name]
            )
        if skip_init and isinstance(model, FSDPModule):
            model.fsdp_shard(self, parallel_dims)
        else:
            model.apply_fsdp(self, parallel_dims)

    def init(self, model: FSDPModuleBase, parallel_dims: ParallelDims) -> None:
        from fake_fsdp import FakeFSDPModule  # noqa: PLC0415

        from ydt_core.distributed.fsdp import FSDPModule  # noqa: PLC0415

        if isinstance(model, FSDPModule):
            if not isinstance(model, FakeFSDPModule):
                raise TypeError("Expected a FakeFSDP-wrapped model")
            torch.cuda.empty_cache()
            model.fsdp_init(model, self, parallel_dims)
            model._get_fsdp_state()._lazy_init(
                yccl_handle=None, process_group_to_yccl_handle=None
            )

    def set_forward_prefetch(
        self, module: torch.nn.Module, modules: list[torch.nn.Module]
    ) -> None:
        from fake_fsdp import FakeFSDPModule  # noqa: PLC0415

        assert isinstance(module, FakeFSDPModule)
        assert all(isinstance(target, FakeFSDPModule) for target in modules)
        module.set_modules_to_forward_prefetch(cast("list[FakeFSDPModule]", modules))

    def set_backward_prefetch(
        self, module: torch.nn.Module, modules: list[torch.nn.Module]
    ) -> None:
        from fake_fsdp import FakeFSDPModule  # noqa: PLC0415

        assert isinstance(module, FakeFSDPModule)
        assert all(isinstance(target, FakeFSDPModule) for target in modules)
        module.set_modules_to_backward_prefetch(cast("list[FakeFSDPModule]", modules))

    def set_auto_reshard_after_forward(
        self, module: torch.nn.Module, enabled: bool
    ) -> None:
        from fake_fsdp import FakeFSDPModule  # noqa: PLC0415

        assert isinstance(module, FakeFSDPModule)
        module._get_fsdp_state()._auto_reshard_after_forward = enabled
