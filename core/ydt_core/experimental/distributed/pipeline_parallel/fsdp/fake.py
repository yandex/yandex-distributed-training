from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from ydt_core.distributed.fake_fsdp import fp8_shard_alignment
from ydt_core.experimental.distributed.pipeline_parallel.resources import MeshTopology

from ._api import FSDPBindingTransition, binding_transition, snapshot_module_parameters
from .yafsdp import YaFSDPOpProvider

if TYPE_CHECKING:
    import torch
    from fake_fsdp import FakeFSDPConfig
    from torch.distributed.device_mesh import DeviceMesh

    from ydt_core.distributed.fake_fsdp import FakeFSDPMixedPrecisionPolicyConfig


class FakeFSDPOpProvider(YaFSDPOpProvider):
    def __init__(
        self,
        *,
        fake_config: FakeFSDPConfig,
        rendezvous_scope: object | None = None,
        **kwargs: Any,
    ) -> None:
        self.fake_config = fake_config
        super().__init__(**kwargs)
        self.param_group.rendezvous_scope = rendezvous_scope
        self.physical_resources = self.simulated_topology(
            fake_config
        ).physical_resources
        self.buffer_size_bytes_params = sum(
            numel
            * (
                dtype or self.param_group.param_dtype or self.param_group.orig_dtype
            ).itemsize
            for dtype, numel in self.param_group.padded_unsharded_param_numel.items()
        )

    @property
    def fsdp_size(self) -> int:
        return self.fake_config.fake_fsdp_size

    @staticmethod
    def to_empty(
        module: torch.nn.Module,
        *,
        device: torch.device | str | int | None,
        recurse: bool = True,
    ) -> torch.nn.Module:
        from fake_fsdp._init import materialize_module  # noqa: PLC0415

        return materialize_module(module, device=device, recurse=recurse)

    @staticmethod
    def simulated_topology(config: FakeFSDPConfig) -> MeshTopology:
        intra = min(config.gpus_per_host, config.fake_fsdp_size)
        return MeshTopology(intra, config.fake_fsdp_size // intra)

    def _create_param_group(
        self,
        parameters: list[torch.nn.Parameter],
        modules: list[torch.nn.Module],
        mesh: DeviceMesh,
        device: torch.device,
        reshard_after_forward: bool | None,
    ) -> Any:
        from fake_fsdp._common import FSDPMeshInfo  # noqa: PLC0415
        from fake_fsdp._init import (  # noqa: PLC0415
            _get_post_forward_mesh_info,
            _move_states_to_device,
        )
        from fake_fsdp._param_group import YaFSDPParamGroup  # noqa: PLC0415

        mesh_info = FSDPMeshInfo(mesh, shard_mesh_dim=0)
        post_forward_mesh_info = _get_post_forward_mesh_info(
            reshard_after_forward if reshard_after_forward is not None else True,
            mesh_info,
        )
        buffers = list(
            dict.fromkeys(buffer for module in modules for buffer in module.buffers())
        )
        # Full parameters may be meta tensors; only virtual shards are materialized.
        _move_states_to_device([], buffers, device)
        self.shard_alignment = fp8_shard_alignment(parameters)
        return YaFSDPParamGroup(
            parameters,
            tuple(modules),
            mesh_info,
            post_forward_mesh_info,
            device,
            cast(
                "FakeFSDPMixedPrecisionPolicyConfig", self.mp_policy_config
            ).get_mp_policy(),
            shard_alignment=self.shard_alignment,
            fake_config=self.fake_config,
        )

    def reset_sharded_params(self) -> None:
        super().reset_sharded_params()
        if not self.is_initialized:
            self.lazy_init()

    def all_gather(self) -> FSDPBindingTransition:
        from fake_fsdp._common import TrainingState  # noqa: PLC0415

        before = snapshot_module_parameters(self.param_group)
        if not self.is_initialized:
            self.lazy_init()
        self.param_group._training_state = TrainingState.FORWARD
        self.param_group.unshard()
        self.param_group.wait_for_unshard()
        self.param_group._training_state = TrainingState.IDLE
        return binding_transition(before, snapshot_module_parameters(self.param_group))

    def finalize_backward(self) -> None:
        super().finalize_backward()
        rendezvous = self.param_group.simulation.rendezvous
        if rendezvous is not None and rendezvous.handle is not None:
            rendezvous.handle.process_profiling_events()
