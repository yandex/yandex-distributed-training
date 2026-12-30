import logging
from typing import TYPE_CHECKING, Any, ClassVar

import attrs
import cattrs
import torch.nn as nn
import tyro
from cattrs.strategies import configure_tagged_union
from torch.distributed.device_mesh import DeviceMesh

from ydt_core.distributed.activation_checkpointing import unwrap_module
from ydt_core.distributed.expert_parallel._base import shard_experts as shard_experts
from ydt_core.distributed.parallel_dims import ParallelDims

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ydt_core.distributed.expert_parallel._base import ExpertTokenDispatcher
    from ydt_core.nn.modules.moe.experts import MoEMLPConfig


class EPModule(nn.Module):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.ep_mesh: DeviceMesh | None = None

    def apply_ep(self, config: "EPConfig", ep_mesh: DeviceMesh) -> None:
        self.ep_mesh = ep_mesh
        for child in self.children():
            if isinstance(child := unwrap_module(child), EPModule):
                child.apply_ep(config, ep_mesh)

    @property
    def ep_degree(self) -> int:
        return self.ep_mesh.size() if self.ep_mesh is not None else 1


@attrs.define(slots=False)
class AllGatherEPConfig:
    type: ClassVar = "all_gather"
    async_op: bool = True

    def build_token_dispatcher(
        self,
        ep_config: "EPConfig",
        moe_config: "MoEMLPConfig",
        ep_mesh: DeviceMesh,
    ) -> "ExpertTokenDispatcher":
        from ydt_core.distributed.expert_parallel.all_gather import (  # noqa: PLC0415
            AllGatherTokenDispatcher,
        )

        return AllGatherTokenDispatcher(
            ep_config=ep_config,
            moe_config=moe_config,
            ep_mesh=ep_mesh,
            async_op=self.async_op,
        )


@attrs.define(slots=False)
class HybridEPConfig:
    type: ClassVar = "hybrid_ep"
    num_sms: int = 16

    def build_token_dispatcher(
        self,
        ep_config: "EPConfig",
        moe_config: "MoEMLPConfig",
        ep_mesh: DeviceMesh,
    ) -> "ExpertTokenDispatcher":
        try:
            from ydt_core.distributed.expert_parallel.hybrid_ep import (  # noqa: PLC0415
                HybridTokenDispatcher,
            )
        except ModuleNotFoundError as error:
            if error.name != "deep_ep":
                raise
            raise ModuleNotFoundError(
                "HybridEP requires the `deep_ep` module."
            ) from error

        return HybridTokenDispatcher(
            ep_config=ep_config,
            moe_config=moe_config,
            ep_mesh=ep_mesh,
        )


@attrs.define(slots=False)
class EPConfig:
    degree: int = attrs.field(default=tyro.MISSING)
    token_drop_capacity_factor: float | None = attrs.field(default=1.25)
    ep_impl: AllGatherEPConfig | HybridEPConfig = attrs.field(factory=AllGatherEPConfig)

    @degree.validator
    def validate_degree(self, attribute: "attrs.Attribute[int]", value: int) -> None:
        if value is tyro.MISSING:
            return
        if value <= 1:
            raise ValueError("degree must be greater than 1.")

    @token_drop_capacity_factor.validator
    def validate_token_drop_capacity_factor(
        self,
        attribute: "attrs.Attribute[float | None]",
        value: float | None,
    ) -> None:
        if value is None:
            return
        if self.degree is not tyro.MISSING and not (1 <= value < self.degree):
            raise ValueError("token_drop_capacity_factor must be between 1 and degree.")

    @ep_impl.validator
    def validate_ep_impl(
        self,
        attribute: "attrs.Attribute[AllGatherEPConfig | HybridEPConfig]",
        value: AllGatherEPConfig | HybridEPConfig,
    ) -> None:
        if isinstance(value, HybridEPConfig) and self.degree > 8:  # noqa: PLR2004
            raise ValueError("Hybrid EP only works with degree <= 8 for now.")

    def build_token_dispatcher(
        self,
        moe_config: "MoEMLPConfig",
        ep_mesh: DeviceMesh,
    ) -> "ExpertTokenDispatcher":
        return self.ep_impl.build_token_dispatcher(
            ep_config=self,
            moe_config=moe_config,
            ep_mesh=ep_mesh,
        )

    def apply(self, model: EPModule, parallel_dims: ParallelDims) -> None:
        model.apply_ep(self, parallel_dims.meshes["ep"])
        logger.info("Applied EP to the model.")


EPConfigImpl = AllGatherEPConfig | HybridEPConfig
configure_tagged_union(
    EPConfigImpl,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
)
