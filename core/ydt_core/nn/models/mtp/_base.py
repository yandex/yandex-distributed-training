# flake8: noqa: F722
import abc
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, ClassVar, Self, cast

import attrs
import torch
import tyro
from jaxtyping import Float
from torch.distributed._functional_collectives import all_gather_tensor_autograd
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
)
from torch.export import register_dataclass

from ydt_core.adapters import ModelWithHFStateDictAdapter, get_named_modules
from ydt_core.compile import CompileConfig
from ydt_core.data.batch import LMBatchBase
from ydt_core.data.sample import LMSample
from ydt_core.distributed.activation_checkpointing import (
    ActivationCheckpointingConfig,
    ActivationCheckpointingProtocol,
)
from ydt_core.distributed.context_parallel import CPModule
from ydt_core.distributed.expert_parallel import EPModule
from ydt_core.distributed.fsdp import (
    FakeFSDPConfig,
    FSDP2Config,
    FSDPConfig,
    FSDPModule,
    YaFSDPConfig,
)
from ydt_core.distributed.parallel_dims import ParallelDims
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_func_factory,
)
from ydt_core.experimental.optim.optimizers2d.optimizer2d_module import (
    Optimizer2dModule,
)
from ydt_core.experimental.optim.optimizers2d.param import Optimizer2DParam
from ydt_core.fp8 import Float8Config, Float8Module
from ydt_core.hf_format import HFFormat
from ydt_core.logging.metrics.metric import ReduceOp
from ydt_core.nn import flops
from ydt_core.nn.models import LanguageModelConfigRegistry, ModelBase
from ydt_core.nn.models.language_model import (
    LanguageModel,
    LanguageModelCompileConfig,
    ModuleWithForwardHiddenProtocol,
)
from ydt_core.nn.modules import ModuleConfigBase, output, replace_if_missing
from ydt_core.nn.modules.block import (
    SparseTransformerBlockConfigBase,
    TransformerBlockBase,
    TransformerBlockCompileConfig,
    TransformerBlockConfigBase,
)
from ydt_core.nn.modules.mtp import MTPHead, MTPHeadConfig, MTPHeadConfigBase
from ydt_core.nn.modules.norm import RMSNormConfig
from ydt_core.nn.modules.output import OutputFunction
from ydt_core.nn.modules.residual.gated import GatedResidualConfig
from ydt_core.nn.modules.residual.standard import StandardResidualConfig
from ydt_core.nn.modules.transformer import (
    HybridBlockTransformerConfigBase,
    UniformBlockTransformerConfigBase,
)


@dataclass(eq=False)
class MTPPred:
    base_output: torch.Tensor
    mtp_output: torch.Tensor | None


register_dataclass(MTPPred, serialized_type_name="ydt_core.nn.models.mtp.MTPPred")


@attrs.define(slots=False)
class ModelWithMTPHeadConfigBase[
    BatchT: LMBatchBase[LMSample],
    CompileConfigT: CompileConfig,
](ModuleConfigBase["ModelWithMTPBase[BatchT, CompileConfigT]", BatchT], abc.ABC):
    base: ModuleConfigBase[ModelBase[BatchT, torch.Tensor, CompileConfigT]] = (
        attrs.field(kw_only=True)
    )
    transformer_output_after_norm: bool = attrs.field(kw_only=True)
    mtp: MTPHeadConfigBase = attrs.field(factory=MTPHeadConfig)


class ModelWithMTPBase[
    BatchT: LMBatchBase[LMSample],
    CompileConfigT: CompileConfig,
](
    Float8Module,
    EPModule,
    CPModule,
    FSDPModule,
    Optimizer2dModule,
    ModelBase[BatchT, MTPPred, CompileConfigT],
    ActivationCheckpointingProtocol,
    ModelWithHFStateDictAdapter,
):
    config: ModelWithMTPHeadConfigBase[BatchT, CompileConfigT]

    def __init__(self, config: ModelWithMTPHeadConfigBase[BatchT, CompileConfigT]):
        super().__init__(config=config)
        self.base = config.base.build_module()
        self.mtp = config.mtp.build_module()

    def apply_activation_checkpointing(
        self, config: ActivationCheckpointingConfig
    ) -> Self:
        assert isinstance(self.base, ActivationCheckpointingProtocol)
        self.base.apply_activation_checkpointing(config)
        if not config.skip_mtp:
            self.mtp = cast("MTPHead", checkpoint_wrapper(self.mtp))
        return self

    def apply_compile(self, config: CompileConfigT) -> "Self":
        self.base.apply_compile(config)
        if (block_config := self._mtp_block_compile_config(config)) is not None:
            if isinstance(self.config.mtp.block.residual, StandardResidualConfig):
                block_config = attrs.evolve(block_config, residual=None)
            self.mtp.apply_compile(block_config)
        super().apply_compile(config)
        return self

    def _mtp_block_compile_config(
        self, config: CompileConfigT
    ) -> TransformerBlockCompileConfig | None:
        if (
            isinstance(config, LanguageModelCompileConfig)
            and config.transformer is not None
        ):
            return config.transformer.block
        return None

    def apply_float8(self, config: Float8Config) -> None:
        assert isinstance(self.base, Float8Module)
        self.base.apply_float8(config)

    def fsdp_init(
        self,
        root_module: torch.nn.Module,
        config: FSDPConfig,
        parallel_dims: ParallelDims,
    ) -> None:
        if isinstance(config, (YaFSDPConfig, FakeFSDPConfig)):
            # The MTP head reuses the weights of the base model after its forward pass.
            config.set_auto_reshard_after_forward(root_module, False)
        assert isinstance(self.base, FSDPModule)
        self.base.fsdp_init(root_module, config, parallel_dims)

    def warm_up_buffers(self, *, max_position_idx: int | None = None) -> None:
        self.base.warm_up_buffers(max_position_idx=max_position_idx)
        self.mtp.warm_up_buffers(max_position_idx=max_position_idx)

    def transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, Optimizer2DParam]:
        assert isinstance(self.base, Optimizer2dModule)
        return {
            **{
                f"base.{key}": value
                for key, value in self.base.transform_2d(
                    {
                        key.removeprefix("base."): value
                        for key, value in state_dict.items()
                        if key.startswith("base.")
                    }
                ).items()
            },
            **{
                f"mtp.{key}": value
                for key, value in self.mtp.transform_2d(
                    {
                        key.removeprefix("mtp."): value
                        for key, value in state_dict.items()
                        if key.startswith("mtp.")
                    }
                ).items()
            },
        }

    def reverse_transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        assert isinstance(self.base, Optimizer2dModule)
        return {
            **{
                f"base.{key}": value
                for key, value in self.base.reverse_transform_2d(
                    {
                        key.removeprefix("base."): value
                        for key, value in state_dict.items()
                        if key.startswith("base.")
                    }
                ).items()
            },
            **{
                f"mtp.{key}": value
                for key, value in self.mtp.reverse_transform_2d(
                    {
                        key.removeprefix("mtp."): value
                        for key, value in state_dict.items()
                        if key.startswith("mtp.")
                    }
                ).items()
            },
        }

    @property
    def module_fqn_to_index_mapping(self) -> dict[str, int]:
        return {
            **{
                f"base{f'.{fqn}' if fqn else ''}": idx
                for fqn, idx in self.base.module_fqn_to_index_mapping.items()
            },
            **{
                f"mtp{f'.{fqn}' if fqn else ''}": 0
                for fqn, _ in get_named_modules(self.mtp)
            },
        }

    def convert_state_dict_from_hf(
        self, state_dict: dict[str, Any], *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, Any]:
        assert isinstance(self.base, ModelWithHFStateDictAdapter)
        return {
            **self.base.convert_state_dict_from_hf(
                {
                    key: value
                    for key, value in state_dict.items()
                    if not key.startswith("mtp.")
                },
                hf_format=hf_format,
            ),
            **{
                f"mtp.{key}": value
                for key, value in self.mtp.convert_state_dict_from_hf(
                    {
                        key.removeprefix("mtp."): value
                        for key, value in state_dict.items()
                        if key.startswith("mtp.")
                    },
                    hf_format=hf_format,
                ).items()
            },
        }

    def convert_state_dict_to_hf(
        self, state_dict: dict[str, Any], *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, Any]:
        assert isinstance(self.base, ModelWithHFStateDictAdapter)
        return {
            **self.base.convert_state_dict_to_hf(
                {
                    key: value
                    for key, value in state_dict.items()
                    if not key.startswith("mtp.")
                },
                hf_format=hf_format,
            ),
            **{
                f"mtp.{key}": value
                for key, value in self.mtp.convert_state_dict_to_hf(
                    {
                        key.removeprefix("mtp."): value
                        for key, value in state_dict.items()
                        if key.startswith("mtp.")
                    },
                    hf_format=hf_format,
                ).items()
            },
        }

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> Iterable[str]:
        assert isinstance(self.base, ModelWithHFStateDictAdapter)
        return (
            *self.base.hf_fqns(hf_format=hf_format),
            *(f"mtp.{fqn}" for fqn in self.mtp.hf_fqns(hf_format=hf_format)),
        )

    def hf_fqn_to_shard_dim_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        assert isinstance(self.base, ModelWithHFStateDictAdapter)
        return {
            **self.base.hf_fqn_to_shard_dim_mapping(hf_format=hf_format),
            **{
                f"mtp.{fqn}": dim
                for fqn, dim in self.mtp.hf_fqn_to_shard_dim_mapping(
                    hf_format=hf_format
                ).items()
            },
        }

    @property
    def canonical_fqn_to_index_mapping(self) -> dict[str, int]:
        return {
            **self.base.canonical_fqn_to_index_mapping,
            **{f"mtp.{fqn}": 0 for fqn in self.mtp.canonical_fqns},
        }

    @property
    def canonical_fqns(self) -> Iterable[str]:
        return (
            *self.base.canonical_fqns,
            *(f"mtp.{fqn}" for fqn in self.mtp.canonical_fqns),
        )

    @property
    def canonical_fqn_to_shard_dim_mapping(self) -> dict[str, int]:
        return {
            **self.base.canonical_fqn_to_shard_dim_mapping,
            **{
                f"mtp.{fqn}": dim
                for fqn, dim in self.mtp.canonical_fqn_to_shard_dim_mapping.items()
            },
        }

    def convert_state_dict_from_canonical(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, Any]:
        return {
            **{
                f"base.{key}": value
                for key, value in self.base.convert_state_dict_from_canonical(
                    {
                        key: value
                        for key, value in state_dict.items()
                        if not key.startswith("mtp.")
                    }
                ).items()
            },
            **{
                f"mtp.{key}": value
                for key, value in self.mtp.convert_state_dict_from_canonical(
                    {
                        key.removeprefix("mtp."): value
                        for key, value in state_dict.items()
                        if key.startswith("mtp.")
                    }
                ).items()
            },
        }

    def convert_state_dict_to_canonical(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, Any]:
        return {
            **{
                key: value
                for key, value in state_dict.items()
                if not key.startswith(("base.", "mtp."))
            },
            **self.base.convert_state_dict_to_canonical(
                {
                    key.removeprefix("base."): value
                    for key, value in state_dict.items()
                    if key.startswith("base.")
                }
            ),
            **{
                f"mtp.{key}": value
                for key, value in self.mtp.convert_state_dict_to_canonical(
                    {
                        key.removeprefix("mtp."): value
                        for key, value in state_dict.items()
                        if key.startswith("mtp.")
                    }
                ).items()
            },
        }

    def hf_fqn_to_index_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        assert isinstance(self.base, ModelWithHFStateDictAdapter)
        return {
            **self.base.hf_fqn_to_index_mapping(hf_format=hf_format),
            **{f"mtp.{fqn}": 0 for fqn in self.mtp.hf_fqns(hf_format=hf_format)},
        }

    def build_hf_config_dict(
        self,
        *,
        dtype: str | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
    ) -> dict[str, Any]:
        assert isinstance(self.base, ModelWithHFStateDictAdapter)
        result = self.base.build_hf_config_dict(
            dtype=dtype, bos_token_id=bos_token_id, eos_token_id=eos_token_id
        )
        self.config.mtp.update_hf_config(result)
        return result

    def forward(
        self,
        /,
        *,
        batch: BatchT,
        output_function: OutputFunction[BatchT] | None = None,
        mtp_output_function: OutputFunction[BatchT] | None = None,
        compute_mtp: bool = True,
        loss_scale_factor: float | Float[torch.Tensor, ""] | None = None,
    ) -> MTPPred:
        if compute_mtp and (output_function is None) != (mtp_output_function is None):
            raise ValueError("MTP requires both output functions or neither")
        if not compute_mtp and mtp_output_function is not None:
            raise ValueError("mtp_output_function requires compute_mtp=True")

        assert isinstance(self.base, ModuleWithForwardHiddenProtocol)
        hidden, embeddings, transformer_output = self.base.forward_hidden(
            batch=batch,
            loss_scale_factor=loss_scale_factor,
            return_embeddings=compute_mtp,
            return_hidden_before_norm=compute_mtp
            and not self.config.transformer_output_after_norm,
            return_residual_state=compute_mtp
            and self.config.mtp.requires_residual_state,
        )
        # Two head calls keep FSDP from joining the backward paths of the two branches.
        base_output = self.base.forward_output(
            hidden, batch=batch, output_function=output_function
        )
        if output_function is None:
            self.save_activation_stat("logits", base_output, ReduceOp.ABSMAX)
        if not compute_mtp:
            return MTPPred(base_output, None)

        if self.config.transformer_output_after_norm:
            transformer_output = hidden
        assert embeddings is not None and transformer_output is not None
        mtp_hidden = self._forward_mtp_hidden(
            transformer_output, embeddings, batch, loss_scale_factor
        )
        mtp_output = self.base.forward_output(
            mtp_hidden,
            batch=batch,
            output_function=mtp_output_function,
            detach_parameters=self.config.mtp.stop_grad_base_model,
        )
        if mtp_output_function is None:
            self.save_activation_stat("mtp_logits", mtp_output, ReduceOp.ABSMAX)
        return MTPPred(base_output, mtp_output)

    def _forward_mtp_hidden(
        self,
        transformer_output: torch.Tensor,
        embeddings: torch.Tensor,
        batch: BatchT,
        loss_scale_factor: float | torch.Tensor | None,
    ) -> torch.Tensor:
        next_token_embeddings = roll_along_group(
            embeddings, dims=0, shifts=-1, group=self.cp_comm_group
        )
        next_input_ids = (
            roll_along_group(
                batch.input_ids, dims=0, shifts=-1, group=self.cp_comm_group
            )
            if self.mtp.block.engram is not None
            else None
        )
        if self.config.mtp.stop_grad_base_model:
            transformer_output, next_token_embeddings = _detach_mtp_inputs(
                transformer_output, next_token_embeddings
            )

        return self.mtp(
            transformer_output,
            next_token_embeddings,
            input_ids=next_input_ids,
            position_indices=batch.position_indices,
            max_position_idx=batch.max_position_idx,
            sequence_data=batch.sequence_data,
            padding_mask=batch.padding_mask,
            loss_scale_factor=loss_scale_factor,
        )


@attrs.define(slots=False)
class LanguageModelWithMTPConfigBase(
    ModelWithMTPHeadConfigBase[LMBatchBase[LMSample], LanguageModelCompileConfig]
):
    base: LanguageModelConfigRegistry = tyro.constructors.MISSING_NONPROP

    def flops_per_batch(
        self,
        batch: LMBatchBase[LMSample],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        """Add the MTP adapter/block and a second use of the shared vocabulary head.

        MTP skips its head's dW when stop_grad_base_model; adapter dX remains.
        N=tokens, D=base.dim, V=base.num_token_embeddings; FP8 conversion skips MTP.
        """
        sequence_lengths = batch.sequence_data.lengths_cpu.tolist()
        if not sum(sequence_lengths):
            return flops.FlopCount()
        return (
            self.base.flops_per_batch(
                batch.sequence_data,
                precision=precision,
            )
            + self.mtp.flops_per_batch(
                sequence_lengths, precision=precision.without_fp8()
            )
            + output.flops_per_batch(
                sequence_lengths,
                self.base.dim,
                self.base.num_token_embeddings,
                weight_grad=not self.mtp.stop_grad_base_model,
                precision=precision,
            )
        )

    def recompute_flops_per_batch(
        self,
        batch: LMBatchBase[LMSample],
        config: ActivationCheckpointingConfig | None = None,
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
        recompute_logits: bool = False,
    ) -> flops.FlopCount:
        """Replay base blocks and, unless skip_mtp, the MTP adapter/block.

        Liger replays both vocabulary heads independently of checkpoint settings.
        """
        sequence_lengths = batch.sequence_data.lengths_cpu.tolist()
        total = self.base.recompute_flops_per_batch(
            batch.sequence_data,
            config,
            precision=precision,
            recompute_logits=recompute_logits,
        )
        if config is not None and not config.skip_mtp:
            total += self.mtp.flops_per_batch(
                sequence_lengths, precision=precision.without_fp8()
            ).forward_count()
        if recompute_logits:
            total += output.recompute_flops_per_batch(
                sequence_lengths,
                self.base.dim,
                self.base.num_token_embeddings,
                precision=precision,
            )
        return total

    def build_module(self) -> "LanguageModelWithMTP":
        return LanguageModelWithMTP(self)


@attrs.define(slots=False)
class LanguageModelWithMTPConfig(LanguageModelWithMTPConfigBase):
    type: ClassVar[str] = "Native"

    @staticmethod
    def _fill_mtp_defaults(
        mtp: MTPHeadConfig,
        instance: "LanguageModelWithMTPConfig",
    ) -> MTPHeadConfig:
        if instance.base is tyro.constructors.MISSING_NONPROP:
            return mtp

        transformer = instance.base.transformer
        block: TransformerBlockConfigBase[TransformerBlockBase]
        if isinstance(transformer, UniformBlockTransformerConfigBase):
            block = attrs.evolve(transformer.block, residual=StandardResidualConfig())
        elif isinstance(transformer, HybridBlockTransformerConfigBase):
            block = attrs.evolve(
                transformer.full_attention_block, residual=StandardResidualConfig()
            )
        else:
            block = mtp.block
        norm = transformer.norm
        if isinstance(transformer.residual, GatedResidualConfig):
            norm = RMSNormConfig(
                dim=transformer.dim,
                eps=transformer.residual.rms_norm_eps,
                zero_centered=True,
            )
            block = attrs.evolve(block, pre_attn_norm=norm, pre_ffn_norm=norm)
        mtp = replace_if_missing(
            mtp,
            block=block,
            norm=norm,
            load_balancing_loss=transformer.load_balancing_loss,
            z_loss=(
                block.z_loss
                if isinstance(block, SparseTransformerBlockConfigBase)
                else None
            ),
        )
        return attrs.evolve(
            mtp,
            block=attrs.evolve(
                mtp.block,
                initialization=attrs.evolve(
                    mtp.block.initialization,
                    output_std=block.initialization.output_std,
                ),
            ),
        )

    mtp: MTPHeadConfig = attrs.field(
        factory=MTPHeadConfig,
        converter=attrs.Converter(_fill_mtp_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )


class LanguageModelWithMTP(
    ModelWithMTPBase[LMBatchBase[LMSample], LanguageModelCompileConfig]
):
    base: LanguageModel

    def __init__(
        self,
        config: ModelWithMTPHeadConfigBase[
            LMBatchBase[LMSample], LanguageModelCompileConfig
        ],
    ):
        super().__init__(config=config)

    def fsdp_shard(self, config: FSDPConfig, parallel_dims: ParallelDims) -> None:
        # TODO(glikin): optimizations
        # - reshard_after_forward arguments
        # - Explicit backward prefetching for EP (like in LanguageModel.fsdp_init)
        # - maybe shard MTP transformer layer and MTP fc&ln layers together
        fsdp_mesh = parallel_dims.meshes["fsdp"]
        assert isinstance(self.base, FSDPModule)
        self.base.transformer.fsdp_shard_tok_embeddings_and_blocks(
            config=config, parallel_dims=parallel_dims
        )
        output_modules = (
            self.base.transformer.final_residual,
            self.base.transformer.norm,
        )
        config.fully_shard(
            [module for module in output_modules if module is not None],
            mesh=fsdp_mesh,
            reshard_after_forward=True,
        )
        config.fully_shard(
            self.base.output,
            mesh=fsdp_mesh,
            reshard_after_forward=True,
        )
        if isinstance(config, FSDP2Config):
            config.fully_shard(
                self.base,
                mesh=fsdp_mesh,
                reshard_after_forward=False,
            )
        self.mtp.fsdp_shard(config, parallel_dims)
        config.fully_shard(self, mesh=fsdp_mesh)

    def fsdp_init(
        self,
        root_module: torch.nn.Module,
        config: FSDPConfig,
        parallel_dims: ParallelDims,
    ) -> None:
        super().fsdp_init(root_module, config, parallel_dims)
        if not isinstance(config, (YaFSDPConfig, FakeFSDPConfig)):
            return
        # Undoing "bw prefetch list" for output layer which was set in fsdp_init of base model
        config.set_backward_prefetch(self.base.output, [])


@pp_func_factory(physical_resource="GPU")
def _detach_mtp_inputs(
    hidden: torch.Tensor, embeddings: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return hidden.detach(), embeddings.detach()


@pp_func_factory(physical_resource="GPU", op_name="roll_along_group")
def roll_along_group(
    tensor: torch.Tensor,
    shifts: int,
    dims: int,
    group: torch.distributed.ProcessGroup | None,
) -> torch.Tensor:
    """Roll sharded tensor. Same as torch.roll, but torch.roll is applied to unsharded version of `tensor` across `group`.

    Semantics:
    1. gather from `group` and cat tensors along dim `dims`
    2. perform roll
    3. scatter result back to `group`
    """
    if not (shifts == -1 and dims == 0):
        raise NotImplementedError(f"Not implemented for {shifts=} {dims=}")

    if group is None or group.size() == 0:
        return torch.roll(tensor, shifts=-1, dims=0)

    src_dst_send_to_prev = [(src - 1) % group.size() for src in range(group.size())]

    my_tensor_at_0 = tensor[0]
    next_tensor_at_0 = permute_tensor(
        my_tensor_at_0, src_dst=src_dst_send_to_prev, group=group
    )

    rolled_local = torch.roll(tensor, shifts=-1, dims=0)
    rolled_local[-1] = next_tensor_at_0
    return rolled_local


def permute_tensor(
    tensor: torch.Tensor, src_dst: list[int], group: torch.distributed.ProcessGroup
) -> torch.Tensor:
    """Reimplementation of torch.distributed._functional_collectives.permute_tensor because original one gives segmentation fault."""
    # TODO(glikin): Report these segfault cases
    dst_src = reverse_permutation(src_dst)
    return cast(
        "torch.Tensor",
        all_gather_tensor_autograd(tensor.unsqueeze(0), gather_dim=0, group=group),
    )[dst_src[group.rank()]]


def reverse_permutation(permutation: list[int]) -> list[int]:
    reversed_: list[int | None] = [None] * len(permutation)
    for src, dst in enumerate(permutation):
        reversed_[dst] = src
    return reversed_  # type: ignore[return-value]
