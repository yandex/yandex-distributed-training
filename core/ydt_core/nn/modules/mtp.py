# flake8: noqa: F722
from abc import abstractmethod
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, Self, cast

import attrs
import torch
import torch.nn as nn
import tyro
from beartype import beartype
from jaxtyping import Bool, Float, Int, jaxtyped

from ydt_core.adapters import ModuleWithHFStateDictAdapter, get_named_parameters
from ydt_core.compile import CompileConfig, CompiledModuleBase
from ydt_core.data.batch import SequenceData
from ydt_core.distributed.context_parallel import CPModule
from ydt_core.distributed.expert_parallel import EPModule
from ydt_core.distributed.fsdp import (
    DPCPModule,
    FSDPConfig,
)
from ydt_core.distributed.parallel_dims import ParallelDims
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_func_factory,
    pp_module_factory,
)
from ydt_core.experimental.optim.optimizers2d.optimizer2d_module import (
    Optimizer2dModule,
)
from ydt_core.experimental.optim.optimizers2d.param import Optimizer2DParam
from ydt_core.fp8 import Float8Module
from ydt_core.hf_format import HFFormat
from ydt_core.jaxtyping import jaxtyped as ydt_jaxtyped
from ydt_core.nn import flops
from ydt_core.nn.modules import ModuleBase
from ydt_core.nn.modules._base import ModuleConfigBase
from ydt_core.nn.modules.block import (
    SparseTransformerBlock,
    TransformerBlockBase,
    TransformerBlockCompileConfig,
    TransformerBlockConfigBase,
)
from ydt_core.nn.modules.linear import LinearWithResetParameters
from ydt_core.nn.modules.moe import MoE
from ydt_core.nn.modules.moe.router import LoadBalancingLossConfig, ZLossConfig
from ydt_core.nn.modules.norm import NormBase, NormConfigBase, RMSNormConfig
from ydt_core.nn.modules.residual.standard import StandardResidualConfig
from ydt_core.nn.modules.transformer import attach_z_losses

if TYPE_CHECKING:
    from ydt_core.nn.modules.residual._base import FinalResidualRead


def validate_mtp_residual(
    _: "MTPHeadConfig",
    __: "attrs.Attribute[TransformerBlockConfigBase[TransformerBlockBase]]",
    block: TransformerBlockConfigBase[TransformerBlockBase],
) -> None:
    if block is not tyro.constructors.MISSING_NONPROP and not isinstance(
        block.residual, StandardResidualConfig
    ):
        raise ValueError(
            f"MTP heads require block.residual.type=Standard; got {block.residual.type}"
        )


@attrs.define(slots=False)
class MTPHeadConfigBase(ModuleConfigBase["MTPHead"]):
    requires_residual_state: ClassVar[bool] = False
    block: TransformerBlockConfigBase[TransformerBlockBase] = (
        tyro.constructors.MISSING_NONPROP
    )
    norm: NormConfigBase[NormBase] | None = tyro.constructors.MISSING_NONPROP
    load_balancing_loss: LoadBalancingLossConfig | None = (
        tyro.constructors.MISSING_NONPROP
    )
    z_loss: ZLossConfig | None = tyro.constructors.MISSING_NONPROP
    # Keep MTP trainable while preventing its loss from updating the base model.
    stop_grad_base_model: bool = False

    def build_module(self) -> "MTPHead":
        return MTPHead(self)

    @abstractmethod
    def build_adapter(self) -> "MTPHeadAdapterBase": ...

    def hf_block_format(self, hf_format: HFFormat) -> HFFormat:
        # Older MTP checkpoints use per-expert keys even when their base uses packed experts.
        return HFFormat.LEGACY

    def update_hf_config(self, config: dict[str, Any]) -> None:
        config.update(mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False)


@attrs.define(slots=False)
class MTPHeadConfig(MTPHeadConfigBase):
    block: TransformerBlockConfigBase[TransformerBlockBase] = attrs.field(
        default=tyro.constructors.MISSING_NONPROP, validator=validate_mtp_residual
    )
    norm: NormConfigBase[NormBase] = tyro.constructors.MISSING_NONPROP
    hf_packed_experts: bool = False

    def hf_block_format(self, hf_format: HFFormat) -> HFFormat:
        if hf_format is HFFormat.DEFAULT and not self.hf_packed_experts:
            return HFFormat.LEGACY
        return hf_format

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        """The 2D->D adapter adds 12ND^2 forward+backward; add one configured block.

        N=tokens, D=block.dim; the enclosing model counts the vocabulary head.
        """
        rows = sum(sequence_lengths)
        if not rows:
            return flops.FlopCount()
        self.block.validate_z_loss_attachment(self.z_loss)
        return (
            flops.linear(rows, 2 * self.block.dim, self.block.dim, precision=precision)
            + self.block.flops_per_batch(sequence_lengths, precision=precision)
            + self.block.residual.flops_per_batch(
                sequence_lengths,
                dim=self.block.dim,
                num_sublayers=2,
                include_final_read=False,
                precision=precision,
            )
        )

    def build_adapter(self) -> "MTPHeadAdapter":
        return MTPHeadAdapter(self)


class MTPHeadAdapterBase(Optimizer2dModule, ModuleBase, ModuleWithHFStateDictAdapter):
    @abstractmethod
    def forward(
        self, transformer_output: torch.Tensor, next_token_embeddings: torch.Tensor
    ) -> torch.Tensor: ...


@pp_func_factory(physical_resource="GPU", op_name="mtp_aux_loss_scale")
def get_mtp_aux_loss_scale(
    loss_scale_factor: float | Float[torch.Tensor, ""] | None,
) -> float | Float[torch.Tensor, ""]:
    return (loss_scale_factor if loss_scale_factor is not None else 1) * 0.1


@pp_module_factory(physical_resource="GPU", op_name="mtp_head_adapter")
class MTPHeadAdapter(MTPHeadAdapterBase):
    def __init__(self, config: MTPHeadConfig):
        super().__init__()
        self.config = config
        self.proj = LinearWithResetParameters(
            config.block.dim * 2, config.block.dim, bias=False
        )
        self.pre_proj_embedding_norm = config.norm.build_module()
        self.pre_proj_hidden_norm = config.norm.build_module()

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        transformer_output: Float[torch.Tensor, " t {self.config.block.dim}"],
        next_token_embeddings: Float[torch.Tensor, " t {self.config.block.dim}"],
        /,
    ) -> Float[torch.Tensor, "t {self.config.block.dim}"]:
        return self.proj(
            torch.cat(
                [
                    self.pre_proj_embedding_norm(next_token_embeddings),
                    self.pre_proj_hidden_norm(transformer_output),
                ],
                dim=-1,
            )
        )

    def transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, Optimizer2DParam]:
        return {
            key: Optimizer2DParam(value)
            for key, value in state_dict.items()
            if key.startswith("proj.")
        }

    def reverse_transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        return {
            key: value for key, value in state_dict.items() if key.startswith("proj.")
        }

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {
            **{
                f"proj.{key.removeprefix('fc.')}": value
                for key, value in state_dict.items()
                if key.startswith("fc.")
            },
            **{
                f"pre_proj_embedding_norm.{key.removeprefix('pre_fc_norm_embedding.')}": value
                for key, value in state_dict.items()
                if key.startswith("pre_fc_norm_embedding.")
            },
            **{
                f"pre_proj_hidden_norm.{key.removeprefix('pre_fc_norm_hidden.')}": value
                for key, value in state_dict.items()
                if key.startswith("pre_fc_norm_hidden.")
            },
        }

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {
            **{
                f"fc.{key.removeprefix('proj.')}": value
                for key, value in state_dict.items()
                if key.startswith("proj.")
            },
            **{
                f"pre_fc_norm_embedding.{key.removeprefix('pre_proj_embedding_norm.')}": value
                for key, value in state_dict.items()
                if key.startswith("pre_proj_embedding_norm.")
            },
            **{
                f"pre_fc_norm_hidden.{key.removeprefix('pre_proj_hidden_norm.')}": value
                for key, value in state_dict.items()
                if key.startswith("pre_proj_hidden_norm.")
            },
        }

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> Iterable[str]:
        return (
            *(f"fc.{fqn}" for fqn, _ in get_named_parameters(self.proj)),
            *(
                f"pre_fc_norm_embedding.{fqn}"
                for fqn, _ in get_named_parameters(self.pre_proj_embedding_norm)
            ),
            *(
                f"pre_fc_norm_hidden.{fqn}"
                for fqn, _ in get_named_parameters(self.pre_proj_hidden_norm)
            ),
        )


@attrs.define(slots=False)
class MultiStreamMTPAdapterConfig(ModuleConfigBase["MultiStreamMTPAdapter"]):
    dim: int = attrs.field(validator=attrs.validators.gt(0))
    num_streams: int = attrs.field(default=4, validator=attrs.validators.gt(1))
    eps: float = attrs.field(default=1e-6, validator=attrs.validators.gt(0))

    def build_module(self) -> "MultiStreamMTPAdapter":
        return MultiStreamMTPAdapter(self)

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        return flops.linear(
            sum(sequence_lengths) * (self.num_streams + 1),
            self.dim,
            self.dim,
            precision=precision,
        )

    @property
    def residual_dim(self) -> int:
        return self.dim * self.num_streams


class MultiStreamMTPAdapter(
    CompiledModuleBase[CompileConfig],
    MTPHeadAdapterBase,
):
    def __init__(self, config: MultiStreamMTPAdapterConfig):
        super().__init__()
        self.config = config
        self.fc_embedding = nn.Linear(config.dim, config.dim, bias=False)
        self.fc_hidden = nn.Linear(config.dim, config.dim, bias=False)
        width = config.dim * config.num_streams
        self.pre_fc_norm_embedding = RMSNormConfig(
            dim=config.dim, eps=config.eps, zero_centered=True
        ).build_module()
        # Unlike the decoder's HC norm, MTP normalizes all streams together.
        self.pre_fc_norm_hidden = RMSNormConfig(
            dim=width, eps=config.eps, zero_centered=True
        ).build_module()

    @ydt_jaxtyped(typechecker=beartype)
    def forward(
        self,
        transformer_output: Float[torch.Tensor, "*batch {self.config.residual_dim}"],
        next_token_embeddings: Float[torch.Tensor, "*batch {self.config.dim}"],
    ) -> Float[torch.Tensor, "*batch {self.config.residual_dim}"]:
        config = self.config
        embedding = self.fc_embedding(self.pre_fc_norm_embedding(next_token_embeddings))
        hidden = self.pre_fc_norm_hidden(transformer_output).reshape(
            *transformer_output.shape[:-1], config.num_streams, config.dim
        )
        return (self.fc_hidden(hidden) + embedding.unsqueeze(-2)).flatten(-2)

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, torch.Tensor]:
        return {
            name: value
            for name, value in state_dict.items()
            if name in self.hf_fqns(hf_format=hf_format)
        }

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, torch.Tensor]:
        return self.convert_state_dict_from_hf(state_dict, hf_format=hf_format)

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> tuple[str, ...]:
        return (
            "fc_embedding.weight",
            "fc_hidden.weight",
            "pre_fc_norm_embedding.weight",
            "pre_fc_norm_hidden.weight",
        )

    def hf_fqn_to_shard_dim_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        return dict.fromkeys(self.hf_fqns(hf_format=hf_format), 0)

    def transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, Optimizer2DParam]:
        return {
            name: Optimizer2DParam(value)
            for name, value in self.reverse_transform_2d(state_dict).items()
        }

    def reverse_transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        return {
            name: value
            for name, value in state_dict.items()
            if name.startswith(("fc_embedding.", "fc_hidden."))
        }


class MTPHead(
    Float8Module,
    CPModule,
    EPModule,
    DPCPModule,
    CompiledModuleBase[TransformerBlockCompileConfig],
    Optimizer2dModule,
    ModuleBase,
    ModuleWithHFStateDictAdapter,
):
    def __init__(self, config: MTPHeadConfigBase):
        super().__init__()
        self.config = config
        self.adapter = config.build_adapter()
        self.block = config.block.build_module()
        self.norm = config.norm.build_module() if config.norm is not None else None
        self.final_residual: FinalResidualRead[Any] = (
            config.block.residual.build_final_read(dim=config.block.dim)
        )
        if config.load_balancing_loss is not None:
            self.load_balancing_loss = config.load_balancing_loss.build_module()

    def warm_up_buffers(self, *, max_position_idx: int | None = None) -> None:
        self.block.warm_up_buffers(max_position_idx=max_position_idx)

    def apply_compile(self, config: TransformerBlockCompileConfig) -> "Self":
        self.block.apply_compile(config)
        if config.residual is not None:
            self.final_residual.apply_compile(config.residual)
        super().apply_compile(config)
        return self

    def transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, Optimizer2DParam]:
        return {
            **{
                f"adapter.{key}": value
                for key, value in self.adapter.transform_2d(
                    {
                        key.removeprefix("adapter."): value
                        for key, value in state_dict.items()
                        if key.startswith("adapter.")
                    }
                ).items()
            },
            **{
                f"block.{key}": value
                for key, value in self.block.transform_2d(
                    {
                        key.removeprefix("block."): value
                        for key, value in state_dict.items()
                        if key.startswith("block.")
                    }
                ).items()
            },
        }

    def reverse_transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        return {
            **{
                f"adapter.{key}": value
                for key, value in self.adapter.reverse_transform_2d(
                    {
                        key.removeprefix("adapter."): value
                        for key, value in state_dict.items()
                        if key.startswith("adapter.")
                    }
                ).items()
            },
            **{
                f"block.{key}": value
                for key, value in self.block.reverse_transform_2d(
                    {
                        key.removeprefix("block."): value
                        for key, value in state_dict.items()
                        if key.startswith("block.")
                    }
                ).items()
            },
        }

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        transformer_output: Float[torch.Tensor, "t hidden_dim"],
        next_token_embeddings: Float[torch.Tensor, " t {self.config.block.dim}"],
        /,
        *,
        input_ids: Int[torch.Tensor, " t"] | None = None,
        position_indices: Int[torch.Tensor, " t"] | Int[torch.Tensor, "t 3"],
        max_position_idx: int,
        sequence_data: SequenceData,
        padding_mask: Bool[torch.Tensor, " t"] | None,
        loss_scale_factor: float | Float[torch.Tensor, ""] | None,
    ) -> Float[torch.Tensor, "t {self.config.block.dim}"]:
        x = self.adapter(transformer_output, next_token_embeddings)
        if isinstance(self.block, SparseTransformerBlock):
            read_input, expert_score_sums, num_tokens_per_expert, z_loss = self.block(
                x,
                input_ids=input_ids,
                position_indices=position_indices,
                max_position_idx=max_position_idx,
                sequence_data=sequence_data,
                padding_mask=padding_mask,
                loss_scale_factor=get_mtp_aux_loss_scale(loss_scale_factor),
            )
            x = cast("torch.Tensor", read_input)
            if self.config.z_loss is not None and torch.is_grad_enabled():
                assert z_loss is not None
                x = attach_z_losses(x, [z_loss])
            if self.config.load_balancing_loss is not None:
                x = self.load_balancing_loss(
                    x,
                    expert_score_sums_list=[expert_score_sums],
                    num_tokens_per_expert_list=[num_tokens_per_expert],
                    scale_factor=get_mtp_aux_loss_scale(loss_scale_factor),
                )
        else:
            x = cast(
                "torch.Tensor",
                self.block(
                    x,
                    input_ids=input_ids,
                    position_indices=position_indices,
                    max_position_idx=max_position_idx,
                    sequence_data=sequence_data,
                    padding_mask=padding_mask,
                ),
            )
        x = self.final_residual(x)
        if self.norm is not None:
            x = self.norm(x)
        return x

    def fsdp_shard(self, config: FSDPConfig, parallel_dims: ParallelDims) -> None:
        fsdp_mesh = parallel_dims.meshes["fsdp"]
        shard_placement_fn = (
            self.block.feed_forward.experts.shard_placement_fn
            if isinstance(self.block.feed_forward, MoE)
            else None
        )
        if parallel_dims.ep_enabled:
            efsdp_mesh = parallel_dims.meshes["efsdp"]
            assert isinstance(self.block.feed_forward, MoE)
            experts_module = config.fully_shard(
                self.block.feed_forward.experts,
                mesh=efsdp_mesh,
                reshard_after_forward=config.reshard_after_forward,
                shard_placement_fn=shard_placement_fn,
            )
            assert not isinstance(experts_module, list)
            experts_module.set_gradient_divide_factor(
                parallel_dims.fsdp_gradient_divide_factor
            )
        config.fully_shard(
            self,
            mesh=fsdp_mesh,
            reshard_after_forward=config.reshard_after_forward,
            shard_placement_fn=shard_placement_fn,
        )

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {
            **{
                f"adapter.{fqn}": tensor
                for fqn, tensor in self.adapter.convert_state_dict_from_hf(
                    state_dict,
                    hf_format=hf_format,
                ).items()
            },
            **{
                f"block.{fqn}": tensor
                for fqn, tensor in self.block.convert_state_dict_from_hf(
                    {
                        fqn.removeprefix("layers.0."): tensor
                        for fqn, tensor in state_dict.items()
                        if fqn.startswith("layers.0.")
                    },
                    hf_format=self.config.hf_block_format(hf_format),
                ).items()
            },
            **{
                key: value
                for key, value in state_dict.items()
                if key.startswith("norm.") and self.norm is not None
            },
            **{
                f"final_residual.{key}": value
                for key, value in self.final_residual.convert_state_dict_from_hf(
                    state_dict, hf_format=hf_format
                ).items()
            },
        }

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {
            **self.adapter.convert_state_dict_to_hf(
                {
                    fqn.removeprefix("adapter."): tensor
                    for fqn, tensor in state_dict.items()
                    if fqn.startswith("adapter.")
                },
                hf_format=hf_format,
            ),
            **{
                f"layers.0.{fqn}": tensor
                for fqn, tensor in self.block.convert_state_dict_to_hf(
                    {
                        fqn.removeprefix("block."): tensor
                        for fqn, tensor in state_dict.items()
                        if fqn.startswith("block.")
                    },
                    hf_format=self.config.hf_block_format(hf_format),
                ).items()
            },
            **{
                key: value
                for key, value in state_dict.items()
                if key.startswith("norm.") and self.norm is not None
            },
            **self.final_residual.convert_state_dict_to_hf(
                {
                    key.removeprefix("final_residual."): value
                    for key, value in state_dict.items()
                    if key.startswith("final_residual.")
                },
                hf_format=hf_format,
            ),
        }

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> Iterable[str]:
        return (
            *self.adapter.hf_fqns(hf_format=hf_format),
            *(
                f"layers.0.{fqn}"
                for fqn in self.block.hf_fqns(
                    hf_format=self.config.hf_block_format(hf_format)
                )
            ),
            *(
                (f"norm.{fqn}" for fqn, _ in get_named_parameters(self.norm))
                if self.norm is not None
                else ()
            ),
            *self.final_residual.hf_fqns(hf_format=hf_format),
        )

    def hf_fqn_to_shard_dim_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        return {
            **self.adapter.hf_fqn_to_shard_dim_mapping(hf_format=hf_format),
            **{
                f"layers.0.{fqn}": dim
                for fqn, dim in self.block.hf_fqn_to_shard_dim_mapping(
                    hf_format=self.config.hf_block_format(hf_format)
                ).items()
            },
            **(
                {f"norm.{fqn}": 0 for fqn, _ in get_named_parameters(self.norm)}
                if self.norm is not None
                else {}
            ),
            **self.final_residual.hf_fqn_to_shard_dim_mapping(hf_format=hf_format),
        }
