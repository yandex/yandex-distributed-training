# adopted from https://github.com/pytorch/torchtitan/blob/main/torchtitan/train.py
# flake8: noqa: F722
import abc
import contextlib
from collections.abc import Generator, Iterable
from typing import TYPE_CHECKING, Any, Self

import attrs
import torch
import torch.nn as nn
from beartype import beartype
from jaxtyping import Float

from ydt_core.adapters import (
    ModelWithCanonicalStateDictAdapter,
    ModelWithHFStateDictAdapter,
    ModelWithModuleFqnToIndexMapping,
)
from ydt_core.compile import CompileConfig, CompiledModuleBase
from ydt_core.data.batch import Batch
from ydt_core.distributed.activation_checkpointing import (
    ActivationCheckpointingConfig,
    ActivationCheckpointingProtocol,
    unwrap_module,
)
from ydt_core.distributed.context_parallel import CPModule
from ydt_core.distributed.expert_parallel import EPModule
from ydt_core.distributed.fsdp import (
    FSDPConfig,
    FSDPModule,
)
from ydt_core.distributed.parallel_dims import ParallelDims
from ydt_core.experimental.optim.optimizers2d.optimizer2d_module import (
    Optimizer2dModule,
)
from ydt_core.experimental.optim.optimizers2d.param import Optimizer2DParam
from ydt_core.fp8 import Float8Module
from ydt_core.hf_format import HFFormat
from ydt_core.jaxtyping import jaxtyped
from ydt_core.loss import FusedLossModuleBase, LossConfigBase
from ydt_core.nn import flops
from ydt_core.nn.models import ModelBase
from ydt_core.nn.modules import (
    ModuleBase,
    ModuleConfigBase,
)
from ydt_core.nn.modules.output import ModuleWithOutputFunctionSupport

if TYPE_CHECKING:
    from _typeshed import DataclassInstance


class TrainModelBase[BatchT: Batch, CompileConfigT: CompileConfig](
    CompiledModuleBase[CompileConfigT],
    ModuleBase,
    ModelWithModuleFqnToIndexMapping,
    abc.ABC,
):
    def __init__(self, *, config: ModuleConfigBase[Self]) -> None:
        super().__init__()
        self.config = config

    @abc.abstractmethod
    def forward(
        self,
        /,
        *,
        batch: BatchT,
        masked_loss_scale_factor: float | Float[torch.Tensor, ""] | None = None,
        loss_scale_factor: float | Float[torch.Tensor, ""] | None = None,
    ) -> Float[torch.Tensor, ""]: ...

    @contextlib.contextmanager
    def train_mode(self, enabled: bool) -> Generator[None, None, None]:
        module_to_training: dict[nn.Module, bool] = {}
        for module in self.modules():
            module_to_training[module] = module.training
            module.training = enabled
        yield
        for module, training in module_to_training.items():
            module.training = training

    @contextlib.contextmanager
    def disable_compile(self) -> Generator[None, None, None]:
        with contextlib.ExitStack() as stack:
            for module in self.modules():
                if module is self:
                    continue
                if isinstance(module := unwrap_module(module), CompiledModuleBase):
                    stack.enter_context(module.disable_compile())
            stack.enter_context(super().disable_compile())
            yield


@attrs.define(slots=False)
class TrainModelConfigBase[
    BatchT: Batch,
    PredT: torch.Tensor | DataclassInstance,
    BaseCompileConfigT: CompileConfig,
](ModuleConfigBase["TrainModel[BatchT, PredT, BaseCompileConfigT]", BatchT]):
    base: ModuleConfigBase[ModelBase[BatchT, PredT, BaseCompileConfigT]] = attrs.field(
        kw_only=True
    )
    loss: LossConfigBase[PredT, BatchT] = attrs.field(kw_only=True)

    def flops_per_batch(
        self, batch: BatchT, *, precision: flops.FlopPrecision = flops.DEFAULT_PRECISION
    ) -> flops.FlopCount:
        return self.base.flops_per_batch(batch, precision=precision)

    def recompute_flops_per_batch(
        self,
        batch: BatchT,
        config: ActivationCheckpointingConfig | None = None,
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        return self.base.recompute_flops_per_batch(batch, config, precision=precision)

    def build_module(self) -> "TrainModel[BatchT, PredT, BaseCompileConfigT]":
        return TrainModel(self)


@attrs.define(slots=False)
class TrainModelCompileConfig[BaseCompileConfigT: CompileConfig](CompileConfig):
    base: BaseCompileConfigT | None = None
    loss: CompileConfig | None = None


def scale_loss(
    loss: torch.Tensor, masked_loss_scale_factor: float | torch.Tensor | None
) -> torch.Tensor:
    return loss if masked_loss_scale_factor is None else loss * masked_loss_scale_factor


class TrainModel[
    BatchT: Batch,
    PredT: torch.Tensor | DataclassInstance,
    BaseCompileConfigT: CompileConfig,
](
    Float8Module,
    EPModule,
    FSDPModule,
    CPModule,
    Optimizer2dModule,
    TrainModelBase[BatchT, TrainModelCompileConfig[BaseCompileConfigT]],
    ActivationCheckpointingProtocol,
    ModelWithHFStateDictAdapter,
    ModelWithCanonicalStateDictAdapter,
):
    config: TrainModelConfigBase[BatchT, PredT, BaseCompileConfigT]

    def __init__(self, config: TrainModelConfigBase[BatchT, PredT, BaseCompileConfigT]):
        super().__init__(config=config)
        self.base = config.base.build_module()
        self.loss = config.loss.build_module()
        if isinstance(self.loss, FusedLossModuleBase) and not isinstance(
            self.base, ModuleWithOutputFunctionSupport
        ):
            raise TypeError(
                f"{type(self.loss).__name__} requires ModuleWithOutputFunctionSupport, "
                f"but {type(self.base).__name__} does not support output functions"
            )

    @property
    def module_fqn_to_index_mapping(self) -> dict[str, int]:
        return {
            f"base{f'.{fqn}' if fqn else ''}": index
            for fqn, index in self.base.module_fqn_to_index_mapping.items()
        }

    def warm_up_buffers(self, *, max_position_idx: int | None = None) -> None:
        self.base.warm_up_buffers(max_position_idx=max_position_idx)

    def transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, Optimizer2DParam]:
        assert isinstance(self.base, Optimizer2dModule)
        base_sd = {
            key.removeprefix("base."): value
            for key, value in state_dict.items()
            if key.startswith("base.")
        }
        return {
            f"base.{key}": value
            for key, value in self.base.transform_2d(base_sd).items()
        }

    def reverse_transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        assert isinstance(self.base, Optimizer2dModule)
        base_sd = {
            key.removeprefix("base."): value
            for key, value in state_dict.items()
            if key.startswith("base.")
        }
        return {
            f"base.{key}": value
            for key, value in self.base.reverse_transform_2d(base_sd).items()
        }

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        /,
        *,
        batch: BatchT,
        masked_loss_scale_factor: float | Float[torch.Tensor, ""] | None = None,
        loss_scale_factor: float | Float[torch.Tensor, ""] | None = None,
    ) -> Float[torch.Tensor, ""]:
        if isinstance(self.loss, FusedLossModuleBase):
            assert isinstance(self.base, ModuleWithOutputFunctionSupport)
            loss = self.base(
                batch=batch,
                output_function=self.loss,
                loss_scale_factor=loss_scale_factor,
            )
        else:
            pred = self.base(batch=batch, loss_scale_factor=loss_scale_factor)
            loss = self.loss(pred, batch=batch)

        return scale_loss(loss, masked_loss_scale_factor)

    def apply_compile(
        self, config: TrainModelCompileConfig[BaseCompileConfigT]
    ) -> Self:
        if config.base is not None:
            self.base.apply_compile(config.base)
        if config.loss is not None:
            self.loss.apply_compile(config.loss)
        super().apply_compile(config)
        return self

    def apply_activation_checkpointing(
        self, config: ActivationCheckpointingConfig
    ) -> Self:
        assert isinstance(self.base, ActivationCheckpointingProtocol)
        self.base.apply_activation_checkpointing(config)
        return self

    def fsdp_shard(self, config: FSDPConfig, parallel_dims: ParallelDims) -> None:
        assert isinstance(self.base, FSDPModule)
        self.base.fsdp_shard(config, parallel_dims)
        fsdp_mesh = parallel_dims.meshes["fsdp"]
        config.fully_shard(
            self,
            mesh=fsdp_mesh,
            reshard_after_forward=False,
        )

    def fsdp_init(
        self,
        root_module: torch.nn.Module,
        config: FSDPConfig,
        parallel_dims: ParallelDims,
    ) -> None:
        assert isinstance(self.base, FSDPModule)
        self.base.fsdp_init(root_module, config, parallel_dims)

    def build_hf_config_dict(
        self,
        *,
        dtype: str | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
    ) -> dict[str, Any]:
        assert isinstance(self.base, ModelWithHFStateDictAdapter)
        return self.base.build_hf_config_dict(
            dtype=dtype,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
        )

    def hf_fqn_to_index_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        assert isinstance(self.base, ModelWithHFStateDictAdapter)
        return self.base.hf_fqn_to_index_mapping(hf_format=hf_format)

    def hf_index_to_fqns_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[int, list[str]]:
        assert isinstance(self.base, ModelWithHFStateDictAdapter)
        return self.base.hf_index_to_fqns_mapping(hf_format=hf_format)

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        assert isinstance(self.base, ModelWithHFStateDictAdapter)
        return self.base.convert_state_dict_from_hf(state_dict, hf_format=hf_format)

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        assert isinstance(self.base, ModelWithHFStateDictAdapter)
        return self.base.convert_state_dict_to_hf(state_dict, hf_format=hf_format)

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> Iterable[str]:
        assert isinstance(self.base, ModelWithHFStateDictAdapter)
        return self.base.hf_fqns(hf_format=hf_format)

    def hf_fqn_to_shard_dim_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        assert isinstance(self.base, ModelWithHFStateDictAdapter)
        return self.base.hf_fqn_to_shard_dim_mapping(hf_format=hf_format)

    @property
    def canonical_fqn_to_index_mapping(self) -> dict[str, int]:
        return self.base.canonical_fqn_to_index_mapping

    @property
    def canonical_index_to_fqns_mapping(self) -> dict[int, list[str]]:
        return self.base.canonical_index_to_fqns_mapping

    def convert_state_dict_from_canonical(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, Any]:
        return {
            f"base.{key}": value
            for key, value in self.base.convert_state_dict_from_canonical(
                state_dict
            ).items()
        }

    def convert_state_dict_to_canonical(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, Any]:
        return self.base.convert_state_dict_to_canonical(
            {
                key.removeprefix("base."): value
                for key, value in state_dict.items()
                if key.startswith("base.")
            }
        )

    @property
    def canonical_fqns(self) -> Iterable[str]:
        return self.base.canonical_fqns

    @property
    def canonical_fqn_to_shard_dim_mapping(self) -> dict[str, int]:
        return self.base.canonical_fqn_to_shard_dim_mapping
