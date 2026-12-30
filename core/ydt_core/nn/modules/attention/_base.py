import abc
from dataclasses import dataclass
from typing import Generic, Self, TypeVar

import attrs
import tyro
from torch import Tensor

from ydt_core.adapters import ModuleWithHFStateDictAdapter
from ydt_core.compile import CompileConfig, CompiledModuleBase
from ydt_core.data.attention_mask import AttentionMask
from ydt_core.data.batch import SequenceData
from ydt_core.distributed.context_parallel import CPModule
from ydt_core.experimental.optim.optimizers2d.optimizer2d_module import (
    Optimizer2dModule,
)
from ydt_core.nn.initialization import WeightInitConfig
from ydt_core.nn.modules import ModuleBase, ModuleConfigBase

from .mla import MLACache


@dataclass
class AttentionStateCache:
    k: Tensor | None = None
    v: Tensor | None = None
    q_conv: Tensor | None = None
    k_conv: Tensor | None = None
    v_conv: Tensor | None = None
    recurrent: Tensor | None = None
    sequence_data: SequenceData | None = None
    mla: MLACache | None = None

    def require_kv(self) -> tuple[Tensor, Tensor]:
        if self.k is None or self.v is None:
            raise ValueError("Attention state cache requires k and v tensors")
        return self.k, self.v

    def require_linear(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if (
            self.q_conv is None
            or self.k_conv is None
            or self.v_conv is None
            or self.recurrent is None
        ):
            raise ValueError(
                "Linear attention state cache requires q_conv, k_conv, v_conv, "
                "and recurrent tensors"
            )
        return self.q_conv, self.k_conv, self.v_conv, self.recurrent


AttentionModuleT_co = TypeVar(
    "AttentionModuleT_co", bound="AttentionBase", covariant=True
)


@attrs.define(slots=False)
class AttentionConfigBase(
    ModuleConfigBase[AttentionModuleT_co],
    abc.ABC,
    Generic[AttentionModuleT_co],  # noqa: UP046
):
    dim: int = tyro.MISSING
    bias: bool = tyro.MISSING
    output_bias: bool = tyro.MISSING
    initialization: WeightInitConfig = attrs.field(
        factory=WeightInitConfig,
        kw_only=True,
    )


@attrs.define(slots=False)
class AttentionCompileConfig(CompileConfig):
    rope: CompileConfig | None = None
    norm_gate: CompileConfig | None = None
    qk_norm: CompileConfig | None = None
    sigmoid_gate: CompileConfig | None = None


class AttentionBase(
    CPModule,
    CompiledModuleBase[AttentionCompileConfig],
    Optimizer2dModule,
    ModuleBase,
    abc.ABC,
    ModuleWithHFStateDictAdapter,
):
    def __init__(self, config: AttentionConfigBase[Self]):
        super().__init__()
        self.config = config

    @abc.abstractmethod
    def forward(
        self,
        x: Tensor,
        /,
        *,
        position_indices: Tensor,
        max_position_idx: int,
        sequence_data: SequenceData,
        kv_x: Tensor | None = None,
        kv_sequence_data: SequenceData | None = None,
        state_cache: AttentionStateCache | None = None,
        attention_mask: AttentionMask | None = None,
    ) -> Tensor: ...
