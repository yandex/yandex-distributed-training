import abc
import logging
from collections.abc import Callable
from typing import Any, ClassVar, Literal, cast

import attrs
import cattrs
import torch
import yccl
from cattrs.strategies import configure_tagged_union
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import DataParallelMeshDims, OffloadPolicy
from torch.distributed.fsdp import FSDPModule as InnerFSDP2Module
from torch.distributed.fsdp import MixedPrecisionPolicy as FSDPMixedPrecisionPolicy
from torch.distributed.fsdp import fully_shard as fsdp2_fully_shard
from torch.distributed.fsdp._fully_shard._fsdp_common import (
    FSDPMeshInfo,
    ShardPlacementFnResult,
)
from torch.distributed.utils import _get_root_modules
from ya_fsdp import (
    MixedPrecisionPolicy as YaFSDPMixedPrecisionPolicy,
)
from ya_fsdp import YaFSDPModule as InnerYaFSDPModule
from ya_fsdp import fully_shard as ya_fsdp_fully_shard

from ydt_core.distributed.activation_checkpointing import unwrap_module
from ydt_core.distributed.fake_fsdp import (
    FakeFSDPConfig as FakeFSDPConfig,  # noqa: PLC0414 -- explicit public re-export
)
from ydt_core.distributed.fsdp_config import (
    FSDPConfigBase as FSDPConfigBase,  # noqa: PLC0414 -- public re-export
)
from ydt_core.distributed.fsdp_config import (
    MixedPrecisionPolicyConfigBase as MixedPrecisionPolicyConfigBase,  # noqa: PLC0414 -- public re-export
)
from ydt_core.distributed.parallel_dims import ParallelDims
from ydt_core.dtype import TORCH_DTYPE_MAP
from ydt_core.fp8.fsdp_utils import WeightWithDynamicFloat8CastTensor

logger = logging.getLogger(__name__)

_DEFAULT_OFFLOAD_POLICY = OffloadPolicy()


class DPCPModule(torch.nn.Module):
    dp_cp_comm_group: torch.distributed.ProcessGroup | None
    dp_cp_mesh: DeviceMesh | None

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.dp_cp_comm_group = None
        self.dp_cp_mesh = None

    def apply_dp_cp(
        self,
        dp_cp_mesh: DeviceMesh,
        comm_group: torch.distributed.ProcessGroup | None = None,
    ) -> None:
        self.dp_cp_mesh = dp_cp_mesh
        self.dp_cp_comm_group = (
            comm_group if comm_group is not None else self.dp_cp_mesh.get_group()
        )
        for child in self.children():
            if not isinstance(child := unwrap_module(child), DPCPModule):
                continue
            child.apply_dp_cp(dp_cp_mesh, comm_group)


class FSDPModuleBase(DPCPModule, abc.ABC):
    @abc.abstractmethod
    def apply_fsdp(self, config: "FSDPConfig", parallel_dims: ParallelDims) -> None: ...


class FSDPModule(FSDPModuleBase):
    def apply_fsdp(self, config: "FSDPConfig", parallel_dims: ParallelDims) -> None:
        self.fsdp_shard(config, parallel_dims)
        config.init(self, parallel_dims)

    @abc.abstractmethod
    def fsdp_shard(self, config: "FSDPConfig", parallel_dims: ParallelDims) -> None: ...

    def fsdp_init(
        self,
        root_module: torch.nn.Module,
        config: "FSDPConfig",
        parallel_dims: ParallelDims,
    ) -> None:
        pass


@attrs.define(slots=False)
class FSDP2MixedPrecisionPolicyConfig(
    MixedPrecisionPolicyConfigBase[FSDPMixedPrecisionPolicy]
):
    def get_mp_policy(self) -> FSDPMixedPrecisionPolicy:
        return FSDPMixedPrecisionPolicy(
            param_dtype=(
                TORCH_DTYPE_MAP[self.param_dtype]
                if self.param_dtype is not None
                else None
            ),
            reduce_dtype=(
                TORCH_DTYPE_MAP[self.reduce_dtype]
                if self.reduce_dtype is not None
                else None
            ),
            cast_forward_inputs=self.cast_forward_inputs,
        )


@attrs.define(slots=False)
class FSDP2Config(FSDPConfigBase[FSDPModuleBase, FSDPMixedPrecisionPolicy]):
    type: ClassVar = "FSDP2"
    force_sum_reduction_for_comms: bool = attrs.field(default=False, kw_only=True)
    symm_mem_for_comm: Literal["NCCL"] | None = attrs.field(default=None, kw_only=True)
    mp_policy: FSDP2MixedPrecisionPolicyConfig = attrs.field(
        factory=FSDP2MixedPrecisionPolicyConfig
    )

    def fully_shard(
        self,
        module: torch.nn.Module | list[torch.nn.Module],
        *,
        mesh: DeviceMesh | None = None,
        reshard_after_forward: bool | int | None = None,
        ignored_params: set[torch.nn.Parameter] | None = None,
        shard_placement_fn: Callable[[torch.nn.Parameter], ShardPlacementFnResult]
        | None = None,
        offload_policy: OffloadPolicy = _DEFAULT_OFFLOAD_POLICY,
        dp_mesh_dims: DataParallelMeshDims | None = None,
    ) -> InnerFSDP2Module | list[InnerFSDP2Module]:
        sharded = fsdp2_fully_shard(
            module,
            mesh=mesh,
            reshard_after_forward=reshard_after_forward,
            mp_policy=self.mp_policy.get_mp_policy(),
            ignored_params=ignored_params,
            shard_placement_fn=shard_placement_fn,
            offload_policy=offload_policy,
            dp_mesh_dims=dp_mesh_dims,
        )
        if not self.force_sum_reduction_for_comms and self.symm_mem_for_comm is None:
            return sharded

        # A list of modules shares one FSDP state and both setters affect all its groups.
        root = _get_root_modules(module)[0] if isinstance(module, list) else module
        assert isinstance(root, InnerFSDP2Module)
        # Without a multi-rank reduce-scatter, PyTorch can apply an explicit
        # gradient divide factor twice when SUM is forced.
        if any(
            not isinstance(group.mesh_info, FSDPMeshInfo)
            or group.mesh_info.shard_mesh_size == 1
            for group in root._get_fsdp_state()._fsdp_param_groups
        ):
            return sharded
        if self.force_sum_reduction_for_comms:
            root.set_force_sum_reduction_for_comms(True)
        if self.symm_mem_for_comm is not None:
            root.set_symm_mem_for_comm(self.symm_mem_for_comm)
        return sharded

    def set_backward_prefetch(
        self, module: torch.nn.Module, modules: list[torch.nn.Module]
    ) -> None:
        assert isinstance(module, InnerFSDP2Module)
        assert all(isinstance(target, InnerFSDP2Module) for target in modules)
        module.set_modules_to_backward_prefetch(cast("list[InnerFSDP2Module]", modules))

    def apply(
        self,
        model: FSDPModuleBase,
        parallel_dims: ParallelDims,
        skip_init: bool = False,
    ) -> None:
        super().apply(model, parallel_dims, skip_init)
        if skip_init and isinstance(model, FSDPModule):
            model.fsdp_shard(self, parallel_dims)
        else:
            model.apply_fsdp(self, parallel_dims)
        logger.info("Applied FSDP2 to the model.")

    def init(self, model: FSDPModuleBase, parallel_dims: ParallelDims) -> None:
        if isinstance(model, FSDPModule):
            torch.cuda.empty_cache()
            return model.fsdp_init(model, self, parallel_dims)


@attrs.define(slots=False)
class YaFSDPMixedPrecisionPolicyConfig(
    MixedPrecisionPolicyConfigBase[YaFSDPMixedPrecisionPolicy]
):
    def get_mp_policy(
        self,
    ) -> YaFSDPMixedPrecisionPolicy:
        return YaFSDPMixedPrecisionPolicy(
            param_dtype=(
                TORCH_DTYPE_MAP[self.param_dtype]
                if self.param_dtype is not None
                else None
            ),
            reduce_dtype=(
                TORCH_DTYPE_MAP[self.reduce_dtype]
                if self.reduce_dtype is not None
                else None
            ),
            cast_forward_inputs=self.cast_forward_inputs,
            all_gather_dtype_to_param_cls={
                torch.float8_e4m3fn: WeightWithDynamicFloat8CastTensor
            },
        )


@attrs.define(slots=False)
class YaFSDPConfig(FSDPConfigBase[FSDPModuleBase, YaFSDPMixedPrecisionPolicy]):
    type: ClassVar = "YaFSDP"
    mp_policy: YaFSDPMixedPrecisionPolicyConfig = attrs.field(
        factory=YaFSDPMixedPrecisionPolicyConfig
    )
    yccl_all_gather_send_stages: int | None = attrs.field(
        default=None,
        kw_only=True,
        validator=attrs.validators.optional(attrs.validators.ge(1)),
    )
    yccl_all_gather_stages: int = attrs.field(
        default=1, validator=attrs.validators.ge(1)
    )

    def fully_shard(
        self,
        module: torch.nn.Module | list[torch.nn.Module],
        *,
        mesh: DeviceMesh | None = None,
        reshard_after_forward: bool | None = True,
        ignored_params: set[torch.nn.Parameter] | None = None,
        shard_placement_fn: Callable[[torch.nn.Parameter], ShardPlacementFnResult]
        | None = None,
        shard_alignment: int = 64,
    ) -> InnerYaFSDPModule | list[InnerYaFSDPModule]:
        from ydt_core.nn.modules.residual.mhc import MHCRead  # noqa: PLC0415
        from ydt_core.nn.modules.residual.single_pass_mhc import (  # noqa: PLC0415
            SinglePassMHCRead,
        )

        modules = module if isinstance(module, list) else [module]
        mp_policy = self.mp_policy
        # Inspect direct readers so root and final-output wrappers keep their policy.
        if any(
            isinstance(unwrap_module(reader), (MHCRead, SinglePassMHCRead))
            for candidate in modules
            for reader in unwrap_module(candidate).children()
        ):
            mp_policy = attrs.evolve(mp_policy, cast_forward_inputs=False)
        # YaFSDP shards flattened groups rather than individual tensor dimensions.
        return ya_fsdp_fully_shard(
            module,
            mesh=mesh,
            reshard_after_forward=reshard_after_forward,
            mp_policy=mp_policy.get_mp_policy(),
            ignored_params=ignored_params,
            shard_alignment=shard_alignment,
        )

    def set_forward_prefetch(
        self, module: torch.nn.Module, modules: list[torch.nn.Module]
    ) -> None:
        assert isinstance(module, InnerYaFSDPModule)
        assert all(isinstance(target, InnerYaFSDPModule) for target in modules)
        module.set_modules_to_forward_prefetch(cast("list[InnerYaFSDPModule]", modules))

    def set_backward_prefetch(
        self, module: torch.nn.Module, modules: list[torch.nn.Module]
    ) -> None:
        assert isinstance(module, InnerYaFSDPModule)
        assert all(isinstance(target, InnerYaFSDPModule) for target in modules)
        module.set_modules_to_backward_prefetch(
            cast("list[InnerYaFSDPModule]", modules)
        )

    def apply(
        self,
        model: FSDPModuleBase,
        parallel_dims: ParallelDims,
        skip_init: bool = False,
    ) -> None:
        super().apply(model, parallel_dims, skip_init)
        if skip_init and isinstance(model, FSDPModule):
            model.fsdp_shard(self, parallel_dims)
        else:
            model.apply_fsdp(self, parallel_dims)
        logger.info("Applied YaFSDP to the model.")

    def set_auto_reshard_after_forward(
        self, module: torch.nn.Module, enabled: bool
    ) -> None:
        assert isinstance(module, InnerYaFSDPModule)
        module._get_fsdp_state()._auto_reshard_after_forward = enabled

    def init(self, model: FSDPModuleBase, parallel_dims: ParallelDims) -> None:
        from ydt_core.distributed.vocab_parallel_embedding import (  # noqa: PLC0415
            VocabParallelEmbedding,
        )

        if not isinstance(model, FSDPModule):
            return
        assert isinstance(model, InnerYaFSDPModule)
        torch.cuda.empty_cache()
        model.fsdp_init(model, self, parallel_dims)
        if not self.yccl:
            model._get_fsdp_state()._lazy_init(
                yccl_handle=None,
                process_group_to_yccl_handle=None,
            )
            return

        fsdp_mesh = parallel_dims.meshes["fsdp"]
        if parallel_dims.ep_enabled:
            efsdp_mesh = parallel_dims.meshes["efsdp"]
            yccl_handle = None
            process_group_to_yccl_handle = {
                fsdp_mesh.get_group(): build_yccl_handle(
                    process_group=fsdp_mesh.get_group(),
                    inter_node_rank=parallel_dims.global_meshes["dense_fsdp"][
                        "inter_node"
                    ].get_local_rank(),
                    intra_node_rank=parallel_dims.global_meshes["dense_fsdp"][
                        "intra_node"
                    ].get_local_rank(),
                    all_gather_stages=self.yccl_all_gather_stages,
                    all_gather_send_stages=self.yccl_all_gather_send_stages,
                ),
                efsdp_mesh.get_group(): build_yccl_handle(
                    process_group=efsdp_mesh.get_group(),
                    inter_node_rank=parallel_dims.global_meshes["sparse_fsdp"][
                        "inter_node"
                    ].get_local_rank(),
                    intra_node_rank=parallel_dims.global_meshes["sparse_fsdp"][
                        "intra_node"
                    ].get_local_rank(),
                    all_gather_stages=self.yccl_all_gather_stages,
                    all_gather_send_stages=self.yccl_all_gather_send_stages,
                ),
            }
        else:
            yccl_handle = build_yccl_handle(
                process_group=fsdp_mesh.get_group(),
                inter_node_rank=parallel_dims.global_meshes["dense_fsdp"][
                    "inter_node"
                ].get_local_rank(),
                intra_node_rank=parallel_dims.global_meshes["dense_fsdp"][
                    "intra_node"
                ].get_local_rank(),
                all_gather_stages=self.yccl_all_gather_stages,
                all_gather_send_stages=self.yccl_all_gather_send_stages,
            )
            process_group_to_yccl_handle = None
        if any(
            isinstance(module, VocabParallelEmbedding) for module in model.modules()
        ):
            if process_group_to_yccl_handle is None:
                process_group_to_yccl_handle = {fsdp_mesh.get_group(): yccl_handle}
                yccl_handle = None
            process_group_to_yccl_handle[
                parallel_dims.meshes["embfsdp"].get_group()
            ] = None
        model._get_fsdp_state()._lazy_init(
            yccl_handle=yccl_handle,
            process_group_to_yccl_handle=process_group_to_yccl_handle,
        )


type FSDPConfig = FSDP2Config | YaFSDPConfig | FakeFSDPConfig

configure_tagged_union(
    FSDPConfig,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
)


def build_yccl_handle(
    process_group: torch.distributed.ProcessGroup,
    intra_node_rank: int,
    inter_node_rank: int,
    all_gather_stages: int = 1,
    thread_based_host_func_launcher: bool = False,
    *,
    all_gather_send_stages: int | None = None,
) -> yccl.Handle | None:
    if process_group.size() == 1:
        return None
    yccl_handle = yccl.Handle(
        pg=process_group,
        inter_color=intra_node_rank,
        intra_color=inter_node_rank,
        all_gather_stages=all_gather_stages,
        all_gather_send_stages=all_gather_send_stages,
    )
    if thread_based_host_func_launcher:
        settings = yccl_handle.get_runtime_settings()
        settings.host_func_launcher = yccl.HostFuncLauncherType.THREAD_BASED
        yccl_handle.update_runtime_settings(settings)
    yccl_handle.enable_profiling()
    return yccl_handle
