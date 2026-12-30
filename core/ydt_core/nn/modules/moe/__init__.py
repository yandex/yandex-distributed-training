# flake8: noqa: F722
import abc
from collections.abc import Iterable, Sequence
from typing import Any, ClassVar, Self

import attrs
import cattrs
import torch
import tyro
from beartype import beartype
from cattrs.strategies import configure_tagged_union
from jaxtyping import Bool, Float, Float32, Int32, Integer
from torch import Tensor
from torch.distributed.device_mesh import DeviceMesh

from ydt_core.distributed.expert_parallel import EPConfig, EPModule, shard_experts
from ydt_core.distributed.expert_parallel._base import (
    ExpertTokenDispatcher,
    IdentityTokenDispatcher,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_func_factory,
)
from ydt_core.experimental.optim.optimizers2d.param import Optimizer2DParam
from ydt_core.experimental.sonic_moe import SonicMoEConfig
from ydt_core.fp8 import Float8Module
from ydt_core.hf_format import HFFormat
from ydt_core.jaxtyping import jaxtyped
from ydt_core.logging.metrics.metric import ReduceOp
from ydt_core.nn import flops
from ydt_core.nn.modules import replace_if_missing
from ydt_core.nn.modules.feed_forward import (
    FeedForwardBase,
    FeedForwardCompileConfig,
    FeedForwardConfigBase,
)

from .experts import (
    MoEMLPConfig,
    SharedExpertGatedMLPConfig,
)
from .mxfp8_trtllm_aligned import MXFP8TRTLLMAlignedMoEConfig
from .router import TopKRouterConfig


class MoEForwardImplBase(abc.ABC):
    @staticmethod
    def validate_ep() -> None:
        return None

    @abc.abstractmethod
    def __call__(
        self,
        module: "MoE",
        x: Float[torch.Tensor, "t {module.config.dim}"],
        *,
        padding_mask: Bool[torch.Tensor, " t"] | None,
        routed_expert_ids: Integer[torch.Tensor, "t {module.config.top_k}"] | None,
        replay_token_mask: Bool[torch.Tensor, " t"] | None,
    ) -> tuple[
        Float[torch.Tensor, "t {module.config.dim}"],
        Float32[torch.Tensor, " {module.config.num_experts}"],
        Int32[torch.Tensor, " {module.config.num_experts}"],
    ]: ...


def fill_router_defaults[ConfigT: TopKRouterConfig](
    router: ConfigT,
    self: "MoEConfig",
) -> ConfigT:
    router = replace_if_missing(
        router,
        dim=self.dim,
        bias=self.bias,
        num_experts=self.num_experts,
        top_k=self.top_k,
    )
    if router is tyro.constructors.MISSING_NONPROP:
        return router
    return attrs.evolve(
        router,
        initialization=attrs.evolve(
            router.initialization, input_std=self.initialization.input_std
        ),
    )


def fill_experts_defaults[ConfigT: MoEMLPConfig](
    experts: ConfigT,
    self: "MoEConfig",
) -> ConfigT:
    experts = replace_if_missing(
        experts,
        dim=self.dim,
        bias=self.bias,
        num_experts=self.num_experts,
        top_k=self.top_k,
    )
    return attrs.evolve(
        experts,
        initialization=attrs.evolve(
            experts.initialization,
            input_std=self.initialization.input_std,
            output_std=self.initialization.output_std,
        ),
    )


def fill_shared_expert_defaults(
    shared_expert: SharedExpertGatedMLPConfig | None,
    self: "MoEConfig",
) -> SharedExpertGatedMLPConfig | None:
    if shared_expert is None:
        return None
    shared_expert = replace_if_missing(shared_expert, dim=self.dim, bias=self.bias)
    return attrs.evolve(
        shared_expert,
        initialization=attrs.evolve(
            shared_expert.initialization,
            input_std=self.initialization.input_std,
            output_std=self.initialization.output_std,
        ),
    )


@attrs.define(slots=False)
class MoEConfig(FeedForwardConfigBase["MoE"]):
    type: ClassVar = "MoE"

    num_experts: int = tyro.MISSING
    top_k: int = tyro.MISSING
    router: TopKRouterConfig = attrs.field(
        factory=TopKRouterConfig,
        converter=attrs.Converter(fill_router_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    experts: MoEMLPConfig = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_experts_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    shared_expert: SharedExpertGatedMLPConfig | None = attrs.field(
        default=None,
        converter=attrs.Converter(fill_shared_expert_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        """Sum router/shared work over N tokens and routed work over N*top_k."""
        total = self.router.flops_per_batch(
            sequence_lengths, precision=precision
        ) + self.experts.flops_per_batch(sequence_lengths, precision=precision)
        if self.shared_expert is not None:
            total += self.shared_expert.flops_per_batch(
                sequence_lengths, precision=precision
            )
        return total

    def build_module(self) -> "MoE":
        return MoE(self)


@pp_func_factory(physical_resource="GPU", op_name="shared_expert_add")
def _add(shared_expert_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return shared_expert_out + x


class DefaultMoEForwardImpl(MoEForwardImplBase):
    def __call__(
        self,
        module: "MoE",
        x: Float[torch.Tensor, "t {module.config.dim}"],
        *,
        padding_mask: Bool[torch.Tensor, " t"] | None,
        routed_expert_ids: Integer[torch.Tensor, "t {module.config.top_k}"] | None,
        replay_token_mask: Bool[torch.Tensor, " t"] | None,
    ) -> tuple[
        Float[torch.Tensor, "t {module.config.dim}"],
        Float32[torch.Tensor, " {module.config.num_experts}"],
        Int32[torch.Tensor, " {module.config.num_experts}"],
    ]:
        (
            expert_score_sums,
            top_k_expert_scores,
            top_k_expert_indices,
            num_tokens_per_expert_masked,
        ) = module.router(
            x,
            padding_mask=padding_mask,
            routed_expert_ids=routed_expert_ids,
            replay_token_mask=replay_token_mask,
        )

        expert_x = module.experts.prepare_input(x)
        dispatch_state = module.token_dispatcher.begin_dispatch(
            expert_x,
            top_k_expert_scores,
            top_k_expert_indices,
            module.ep_mesh,
        )

        shared_expert_out: torch.Tensor | None = None
        if module.config.shared_expert is not None:
            shared_expert_out = module.shared_expert(x)

        expert_inputs, combine_ctx = module.token_dispatcher.finish_dispatch(
            dispatch_state
        )
        x = module.experts(*expert_inputs)
        x = module.token_dispatcher.combine(x, module.ep_mesh, combine_ctx)

        if shared_expert_out is not None:
            x = _add(shared_expert_out, x)
            del shared_expert_out

        module.save_activation_stat("output", x, ReduceOp.ABSMAX)
        return x, expert_score_sums, num_tokens_per_expert_masked


class MoE(Float8Module, EPModule, FeedForwardBase):
    config: MoEConfig

    def __init__(self, config: MoEConfig):
        super().__init__(config=config)
        self.router = config.router.build_module()
        self.experts = config.experts.build_module()
        self.token_dispatcher: ExpertTokenDispatcher = IdentityTokenDispatcher(
            num_experts=config.num_experts
        )
        self.forward_impl: MoEForwardImplBase = DefaultMoEForwardImpl()
        if config.shared_expert is not None:
            self.shared_expert = config.shared_expert.build_module()

    def apply_ep(self, config: EPConfig, ep_mesh: DeviceMesh) -> None:
        self.forward_impl.validate_ep()
        super().apply_ep(config, ep_mesh)
        self.token_dispatcher = config.build_token_dispatcher(
            self.experts.config, ep_mesh
        )
        shard_experts(self.experts, ep_mesh)

    def apply_compile(self, config: FeedForwardCompileConfig) -> Self:
        if config.router is not None:
            self.router.apply_compile(config.router)
        if config.experts is not None:
            self.experts.apply_compile(config.experts)
        super().apply_compile(config)
        return self

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        x: Float[torch.Tensor, "t {self.config.dim}"],
        /,
        *,
        padding_mask: Bool[torch.Tensor, " t"] | None = None,
        routed_expert_ids: Integer[torch.Tensor, "t {self.config.top_k}"] | None = None,
        replay_token_mask: Bool[torch.Tensor, " t"] | None = None,
    ) -> tuple[
        Float[torch.Tensor, "t {self.config.dim}"],
        Float32[torch.Tensor, " {self.config.num_experts}"],
        Int32[torch.Tensor, " {self.config.num_experts}"],
    ]:
        return self.forward_impl(
            self,
            x,
            padding_mask=padding_mask,
            routed_expert_ids=routed_expert_ids,
            replay_token_mask=replay_token_mask,
        )

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {
            **{
                f"router.{key}": value
                for key, value in self.router.convert_state_dict_from_hf(
                    {
                        key.removeprefix("gate."): value
                        for key, value in state_dict.items()
                        if key.startswith("gate.")
                    },
                    hf_format=hf_format,
                ).items()
            },
            **{
                f"experts.{key}": value
                for key, value in self.experts.convert_state_dict_from_hf(
                    {
                        key.removeprefix("experts."): value
                        for key, value in state_dict.items()
                        if key.startswith("experts.")
                    },
                    hf_format=hf_format,
                ).items()
            },
            **(
                {
                    f"shared_expert.{key}": value
                    for key, value in self.shared_expert.convert_state_dict_from_hf(
                        state_dict, hf_format=hf_format
                    ).items()
                }
                if self.config.shared_expert is not None
                else {}
            ),
        }

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {
            **{
                f"gate.{key}": value
                for key, value in self.router.convert_state_dict_to_hf(
                    {
                        key.removeprefix("router."): value
                        for key, value in state_dict.items()
                        if key.startswith("router.")
                    },
                    hf_format=hf_format,
                ).items()
            },
            **{
                f"experts.{key}": value
                for key, value in self.experts.convert_state_dict_to_hf(
                    {
                        key.removeprefix("experts."): value
                        for key, value in state_dict.items()
                        if key.startswith("experts.")
                    },
                    hf_format=hf_format,
                ).items()
            },
            **(
                self.shared_expert.convert_state_dict_to_hf(
                    {
                        key.removeprefix("shared_expert."): value
                        for key, value in state_dict.items()
                        if key.startswith("shared_expert.")
                    },
                    hf_format=hf_format,
                )
                if self.config.shared_expert is not None
                else {}
            ),
        }

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> Iterable[str]:
        return (
            *(f"gate.{fqn}" for fqn in self.router.hf_fqns(hf_format=hf_format)),
            *(f"experts.{fqn}" for fqn in self.experts.hf_fqns(hf_format=hf_format)),
            *(
                self.shared_expert.hf_fqns(hf_format=hf_format)
                if self.config.shared_expert is not None
                else ()
            ),
        )

    def hf_fqn_to_shard_dim_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        return {
            **{
                f"gate.{fqn}": dim
                for fqn, dim in self.router.hf_fqn_to_shard_dim_mapping(
                    hf_format=hf_format,
                ).items()
            },
            **{
                f"experts.{fqn}": dim
                for fqn, dim in self.experts.hf_fqn_to_shard_dim_mapping(
                    hf_format=hf_format,
                ).items()
            },
            **(
                self.shared_expert.hf_fqn_to_shard_dim_mapping(
                    hf_format=hf_format,
                )
                if self.config.shared_expert is not None
                else {}
            ),
        }

    def transform_2d(
        self, state_dict: dict[str, Tensor]
    ) -> dict[str, Optimizer2DParam]:
        result: dict[str, Optimizer2DParam] = {
            **{
                f"router.{key}": value
                for key, value in self.router.transform_2d(
                    {
                        key.removeprefix("router."): value
                        for key, value in state_dict.items()
                        if key.startswith("router.")
                    }
                ).items()
            },
            **{
                f"experts.{key}": value
                for key, value in self.experts.transform_2d(
                    {
                        key.removeprefix("experts."): value
                        for key, value in state_dict.items()
                        if key.startswith("experts.")
                    }
                ).items()
            },
        }
        if self.config.shared_expert is not None:
            result.update(
                {
                    f"shared_expert.{key}": value
                    for key, value in self.shared_expert.transform_2d(
                        {
                            key.removeprefix("shared_expert."): value
                            for key, value in state_dict.items()
                            if key.startswith("shared_expert.")
                        }
                    ).items()
                }
            )
        return result

    def reverse_transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        result: dict[str, torch.Tensor] = {
            **{
                f"router.{key}": value
                for key, value in self.router.reverse_transform_2d(
                    {
                        key.removeprefix("router."): value
                        for key, value in state_dict.items()
                        if key.startswith("router.")
                    }
                ).items()
            },
            **{
                f"experts.{key}": value
                for key, value in self.experts.reverse_transform_2d(
                    {
                        key.removeprefix("experts."): value
                        for key, value in state_dict.items()
                        if key.startswith("experts.")
                    }
                ).items()
            },
        }
        if self.config.shared_expert is not None:
            result.update(
                {
                    f"shared_expert.{key}": value
                    for key, value in self.shared_expert.reverse_transform_2d(
                        {
                            key.removeprefix("shared_expert."): value
                            for key, value in state_dict.items()
                            if key.startswith("shared_expert.")
                        }
                    ).items()
                }
            )
        return result


@attrs.define(slots=False)
class DefaultMoEConfig:
    type: ClassVar = "default"

    def apply(self, model: torch.nn.Module) -> None:
        pass


MoEImplConfig = DefaultMoEConfig | SonicMoEConfig | MXFP8TRTLLMAlignedMoEConfig
configure_tagged_union(
    MoEImplConfig,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
)
