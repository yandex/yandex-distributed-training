# flake8: noqa: F722
from __future__ import annotations

import abc
from typing import TYPE_CHECKING, ClassVar, Self, overload

import attrs
import torch
import torch.nn as nn
import tyro
from beartype import beartype
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.placement_types import Shard

from ydt_core.adapters import (
    ModuleWithHFStateDictAdapter,
)
from ydt_core.compile import CompiledModuleBase
from ydt_core.conversion import (
    CanonicalConversionContext,
    CanonicalConversionMixin,
    Combine,
    Conversion,
    ConversionMixin,
    Fuse,
    HFConversionContext,
    Split,
)
from ydt_core.distributed.expert_parallel import EPModule
from ydt_core.experimental.distributed.pipeline_parallel.common import MOE_EXPERT_TAG
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_func_factory,
    pp_module_factory,
)
from ydt_core.experimental.optim.optimizers2d.param import Optimizer2DParam
from ydt_core.fp8 import Float8Config, Float8Module
from ydt_core.fp8.fsdp_utils import WeightWithDynamicFloat8CastTensor
from ydt_core.fp8.permute import aligned_permute, aligned_unpermute
from ydt_core.fp8.swiglu import TMA_ALIGN, moe_swiglu
from ydt_core.fp8.tensor import WEIGHT_QUANT_SIZE, FP8BlockwiseTensor
from ydt_core.hf_format import HFFormat
from ydt_core.jaxtyping import jaxtyped
from ydt_core.logging.metrics.metric import ReduceOp
from ydt_core.nn import flops
from ydt_core.nn.initialization import (
    WeightInitConfig,
    initialize_tensor_normal,
)
from ydt_core.nn.modules import ModuleBase, ModuleConfigBase
from ydt_core.nn.modules.feed_forward import ExpertsCompileConfig
from ydt_core.nn.modules.linear import LinearWithResetParameters
from ydt_core.nn.modules.mlp import GatedLinearUnitConfig, GatedMLP, GatedMLPConfigBase

from .permute import BasePermute, TorchPermute

if TYPE_CHECKING:
    from collections.abc import Sequence

    from jaxtyping import Bool, Float, Int32

    from ydt_core.nn.modules.moe import MoE

HF_PROJ_KEY_MAPPING = {
    "up_proj": "gate_proj",
    "gate_proj": "up_proj",
    "down_proj": "down_proj",
}


class ForwardImplBase(CanonicalConversionMixin, abc.ABC):
    def canonical_conversion(self, ctx: CanonicalConversionContext) -> Conversion:
        return Combine(
            ctx.tensor("up_proj", shard_dim=2),
            ctx.tensor("gate_proj", shard_dim=2),
            ctx.tensor("down_proj", shard_dim=1),
        )

    def reset_parameters(self, module: MoEMLP) -> None:
        initialize_tensor_normal(
            module.up_proj, std=module.config.initialization.input_std
        )
        initialize_tensor_normal(
            module.gate_proj, std=module.config.initialization.input_std
        )
        initialize_tensor_normal(
            module.down_proj, std=module.config.initialization.output_std
        )

    def shard_placement_fn(self, module: MoEMLP, param: nn.Parameter) -> Shard:
        return {
            module.up_proj: Shard(1),
            module.gate_proj: Shard(1),
            module.down_proj: Shard(2),
        }.get(param, Shard(0))

    def prepare_input(
        self,
        x: torch.Tensor | FP8BlockwiseTensor,
    ) -> torch.Tensor | FP8BlockwiseTensor:
        return x

    @jaxtyped(typechecker=beartype)
    def forward_dispatched(
        self,
        module: MoEMLP,
        x: Float[torch.Tensor, "t {module.config.dim}"] | FP8BlockwiseTensor,
        top_k_expert_scores: Float[torch.Tensor, "t {module.config.top_k}"],
        top_k_expert_indices: Int32[torch.Tensor, "t {module.config.top_k}"] | None,
        num_tokens_per_expert: Int32[
            torch.Tensor, " {module.config.num_experts}//{module.ep_degree}"
        ],
        token_drop_threshold: int | None = None,
        num_dropped_tokens: Float[torch.Tensor, ""] | None = None,
    ) -> Float[torch.Tensor, "t {module.config.dim}"]:
        module._assert_fp8_weights_gathered()
        x = module.prepare_input(x)
        if (
            isinstance(module.up_proj, DTensor)
            and isinstance(module.gate_proj, DTensor)
            and isinstance(module.down_proj, DTensor)
        ):
            # Convert parameters from DTensors to plain Tensors, to work with
            # dynamic-shape inputs in EP which cannot be easily expressed as DTensors.
            up_proj = module.up_proj.to_local()
            gate_proj = module.gate_proj.to_local()
            down_proj = module.down_proj.to_local()
            if num_dropped_tokens is not None:
                module.save_activation_stat(
                    "num_dropped_tokens", num_dropped_tokens, ReduceOp.AVG
                )
        else:
            up_proj = module.up_proj
            gate_proj = module.gate_proj
            down_proj = module.down_proj

        return self(
            module,
            x,
            top_k_expert_scores,
            top_k_expert_indices,
            num_tokens_per_expert,
            up_proj,
            gate_proj,
            down_proj,
            token_drop_threshold,
        )

    def forward_routed(
        self,
        experts: MoEMLP,
        module: MoE,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raise TypeError(f"{type(self).__name__} requires precomputed expert routes")

    @abc.abstractmethod
    def __call__(
        self,
        module: MoEMLP,
        x: torch.Tensor | FP8BlockwiseTensor,
        top_k_expert_scores: torch.Tensor,
        top_k_expert_indices: torch.Tensor | None,
        num_tokens_per_expert: torch.Tensor,
        up_proj: torch.Tensor,
        gate_proj: torch.Tensor,
        down_proj: torch.Tensor,
        token_drop_threshold: int | None = None,
    ) -> torch.Tensor: ...


class BF16ForwardImpl(ForwardImplBase):
    def __call__(
        self,
        module: MoEMLP,
        x: torch.Tensor | FP8BlockwiseTensor,
        top_k_expert_scores: torch.Tensor,
        top_k_expert_indices: torch.Tensor | None,
        num_tokens_per_expert: torch.Tensor,
        up_proj: torch.Tensor,
        gate_proj: torch.Tensor,
        down_proj: torch.Tensor,
        token_drop_threshold: int | None = None,
    ) -> torch.Tensor:
        assert isinstance(x, torch.Tensor), "x must be a Tensor in BF16 forward"

        # Kept for unpermute: an impl that does not return permuted scores from
        # permute() merges the unpermuted ones itself (see BasePermute).
        unpermuted_top_k_expert_scores = top_k_expert_scores
        permuted_top_k_expert_scores: torch.Tensor | None = top_k_expert_scores
        if module.permute_impl is not None:
            assert top_k_expert_indices is not None
            (
                x,
                permuted_top_k_expert_scores,
                unpermuted_indices_of_permuted_tokens,
                row_map_id,
            ) = module.permute_impl.permute(
                x, top_k_expert_indices, top_k_expert_scores, token_drop_threshold
            )

        offsets = torch.cumsum(num_tokens_per_expert, dim=0, dtype=torch.int32)
        if module.config.bias:
            assert module.up_proj_bias is not None
            assert module.gate_proj_bias is not None
            assert module.down_proj_bias is not None
            up_proj_bias, gate_proj_bias, down_proj_bias = (
                bias.to_local() if isinstance(bias, DTensor) else bias
                for bias in (
                    module.up_proj_bias,
                    module.gate_proj_bias,
                    module.down_proj_bias,
                )
            )
            rows = torch.arange(x.size(0), device=x.device, dtype=offsets.dtype)
            row_expert = torch.searchsorted(offsets, rows, right=True)
            valid_rows = row_expert < offsets.numel()
            row_expert = row_expert.clamp_max(offsets.numel() - 1)
            # EP capacity rows have no expert; keep their values and gradients zero.
            x = x.masked_fill(~valid_rows.unsqueeze(-1), 0)
            if permuted_top_k_expert_scores is not None:
                permuted_top_k_expert_scores = permuted_top_k_expert_scores.masked_fill(
                    ~valid_rows, 0
                )
        # Under EP the permuted buffer is sized to the token capacity; rows past
        # the routed tokens are never written and hold garbage, so stats stop
        # at the last offset (the sync happens only while stats are collected).
        routed = slice(
            None, int(offsets[-1]) if module.activation_stats_enabled else None
        )

        x, gate = (
            torch._grouped_mm(x, up_proj, offs=offsets),
            torch._grouped_mm(x, gate_proj, offs=offsets),
        )
        if module.config.bias:
            x = (x + up_proj_bias[row_expert]).masked_fill(~valid_rows.unsqueeze(-1), 0)
            gate = (gate + gate_proj_bias[row_expert]).masked_fill(
                ~valid_rows.unsqueeze(-1), 0
            )
        module.save_activation_stat("up", x[routed], ReduceOp.ABSMAX)
        module.save_activation_stat("gate", gate[routed], ReduceOp.ABSMAX)
        x = module.glu(x, gate, permuted_top_k_expert_scores)
        del gate

        module.save_activation_stat("gated_up", x[routed], ReduceOp.ABSMAX)
        x = torch._grouped_mm(x, down_proj, offs=offsets)
        if module.config.bias:
            bias = down_proj_bias[row_expert].masked_fill(~valid_rows.unsqueeze(-1), 0)
            if permuted_top_k_expert_scores is not None:
                bias = bias * permuted_top_k_expert_scores.unsqueeze(-1)
            x = (x + bias).type_as(x)
            x = x.masked_fill(~valid_rows.unsqueeze(-1), 0)
        del permuted_top_k_expert_scores
        module.save_activation_stat("down", x[routed], ReduceOp.ABSMAX)

        if module.permute_impl is not None:
            x = module.permute_impl.unpermute(
                x,
                unpermuted_indices_of_permuted_tokens,
                row_map_id,
                unpermuted_top_k_expert_scores,
            )
        module.save_activation_stat("unpermute_out", x, ReduceOp.ABSMAX)

        return x


class FP8ForwardImpl(ForwardImplBase):
    def shard_placement_fn(self, module: MoEMLP, param: nn.Parameter) -> Shard:
        # FP8 expert weights store the last two dimensions transposed.
        return {
            module.up_proj: Shard(2),
            module.gate_proj: Shard(2),
            module.down_proj: Shard(1),
        }.get(param, Shard(0))

    def canonical_conversion(self, ctx: CanonicalConversionContext) -> Conversion:
        return Combine(
            *(
                ctx.tensor(
                    name,
                    forward_fn=lambda t: t.mT,
                    backward_fn=lambda t: t.mT,
                    shard_dim=dim,
                )
                for name, dim in (("up_proj", 2), ("gate_proj", 2), ("down_proj", 1))
            )
        )

    def prepare_input(
        self,
        x: torch.Tensor | FP8BlockwiseTensor,
    ) -> torch.Tensor | FP8BlockwiseTensor:
        if isinstance(x, FP8BlockwiseTensor):
            return x
        return _fp8_quantize_activations(x)

    def __call__(
        self,
        module: MoEMLP,
        x: torch.Tensor | FP8BlockwiseTensor,
        top_k_expert_scores: torch.Tensor,
        top_k_expert_indices: torch.Tensor | None,
        num_tokens_per_expert: torch.Tensor,
        up_proj: torch.Tensor,
        gate_proj: torch.Tensor,
        down_proj: torch.Tensor,
        token_drop_threshold: int | None = None,
    ) -> torch.Tensor:
        assert isinstance(x, FP8BlockwiseTensor), "x must be a FP8BlockwiseTensor"
        assert x._quant_block_size[0] == 1, "x must be quantized to (1, ...)"
        assert top_k_expert_indices is not None

        x, inverse_offsets, moe_indices, probs = aligned_permute(
            x,
            top_k_expert_indices,
            num_tokens_per_expert,
            TMA_ALIGN,
            token_drop_threshold,
            top_k_expert_scores=top_k_expert_scores,
        )

        assert probs is not None

        x = moe_swiglu(
            x,
            up_proj,
            gate_proj,
            down_proj,
            probs=probs,
            batch_sizes=num_tokens_per_expert,
            moe_indices=moe_indices,
        )

        module.save_activation_stat("down", x, ReduceOp.ABSMAX)

        # probs is applied in moe_swiglu
        x = aligned_unpermute(x, inverse_offsets, probs=None)
        module.save_activation_stat("unpermute_out", x, ReduceOp.ABSMAX)
        return x


@attrs.define(slots=False)
class MoEMLPConfig(ModuleConfigBase["MoEMLP"]):
    dim: int = tyro.MISSING
    num_experts: int = tyro.MISSING
    top_k: int = tyro.MISSING
    hidden_dim: int = attrs.field(kw_only=True)
    bias: bool = False
    glu: GatedLinearUnitConfig = attrs.field(
        kw_only=True,
        validator=attrs.validators.instance_of(GatedLinearUnitConfig),
    )
    initialization: WeightInitConfig = attrs.field(
        factory=WeightInitConfig,
        kw_only=True,
    )

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        """Three expert linears (up, gate, down) over N*top_k token assignments.

        Forward+backward is 18N*top_k*dim*hidden_dim; do not multiply by experts.
        FP8 uses FP8 forward/dX and BF16 dWeight.
        """
        if self.top_k > self.num_experts:
            raise ValueError("Cannot select more experts than exist")
        assignments = sum(sequence_lengths) * self.top_k
        return 2 * flops.grouped_linear(
            assignments, self.dim, self.hidden_dim, precision=precision.for_experts()
        ) + flops.grouped_linear(
            assignments, self.hidden_dim, self.dim, precision=precision.for_experts()
        )

    def build_module(self) -> MoEMLP:
        return MoEMLP(self)


@pp_func_factory("GPU", "fp8_quantize_activations")
def _fp8_quantize_activations(x: torch.Tensor) -> FP8BlockwiseTensor:
    x = FP8BlockwiseTensor.to_activations(x)
    return x


@pp_module_factory(physical_resource="GPU", op_name=MOE_EXPERT_TAG)
class MoEMLP(
    ConversionMixin,
    Float8Module,
    EPModule,
    CompiledModuleBase[ExpertsCompileConfig],
    ModuleBase,
    ModuleWithHFStateDictAdapter,
):
    up_proj_bias: nn.Parameter | None
    gate_proj_bias: nn.Parameter | None
    down_proj_bias: nn.Parameter | None

    def __init__(self, config: MoEMLPConfig):
        super().__init__()
        self.config = config
        self.up_proj = nn.Parameter(
            torch.empty(config.num_experts, config.dim, config.hidden_dim)
        )
        self.gate_proj = nn.Parameter(
            torch.empty(config.num_experts, config.dim, config.hidden_dim)
        )
        self.down_proj = nn.Parameter(
            torch.empty(config.num_experts, config.hidden_dim, config.dim)
        )
        for name, dim in (
            ("up_proj_bias", config.hidden_dim),
            ("gate_proj_bias", config.hidden_dim),
            ("down_proj_bias", config.dim),
        ):
            self.register_parameter(
                name,
                nn.Parameter(torch.empty(config.num_experts, dim))
                if config.bias
                else None,
            )

        self.permute_impl: BasePermute | None = TorchPermute(config)
        self.forward_impl: ForwardImplBase = BF16ForwardImpl()
        self._fp8_quant_all_gather = False
        self.glu = config.glu.build_module()
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        self.forward_impl.reset_parameters(self)
        for bias in (self.up_proj_bias, self.gate_proj_bias, self.down_proj_bias):
            if bias is not None:
                nn.init.zeros_(bias)

    def apply_compile(self, config: ExpertsCompileConfig) -> Self:
        if config.glu is not None:
            self.glu.apply_compile(config.glu)
        super().apply_compile(config)
        return self

    def apply_float8(self, config: Float8Config) -> None:
        if self.config.glu != GatedLinearUnitConfig(activation_fn="SiLU"):
            raise ValueError("FP8 MoE requires default SiLU")
        if self.config.bias:
            raise ValueError("FP8 MoE does not support expert biases")
        self._fp8_quant_all_gather = config.quant_all_gather
        self.forward_impl = FP8ForwardImpl()
        weights = self.forward_impl.convert_state_dict_from_canonical(
            {
                "up_proj": self.up_proj.data,
                "gate_proj": self.gate_proj.data,
                "down_proj": self.down_proj.data,
            }
        )
        for name, tensor in weights.items():
            weight = tensor.contiguous()
            projection = (
                WeightWithDynamicFloat8CastTensor(
                    weight, block_size=WEIGHT_QUANT_SIZE, dtype=torch.float8_e4m3fn
                )
                if config.quant_all_gather
                else weight
            )
            setattr(
                self,
                name,
                nn.Parameter(
                    projection, requires_grad=getattr(self, name).requires_grad
                ),
            )

    def _assert_fp8_weights_gathered(
        self, names: tuple[str, ...] = ("up_proj", "gate_proj", "down_proj")
    ) -> None:
        if not (
            self._fp8_quant_all_gather and isinstance(self.forward_impl, FP8ForwardImpl)
        ):
            return
        for name in names:
            w = getattr(self, name)
            w = w._local_tensor if isinstance(w, DTensor) else w
            assert isinstance(w, FP8BlockwiseTensor), (
                f"MoEMLP.{name}: expected FP8BlockwiseTensor, got {type(w).__name__}"
            )

    def canonical_conversion(self, ctx: CanonicalConversionContext) -> Conversion:
        weights = self.forward_impl.canonical_conversion(ctx)
        if not self.config.bias:
            return weights
        return Combine(
            weights,
            *(ctx.tensor(f"{name}_bias", shard_dim=1) for name in HF_PROJ_KEY_MAPPING),
        )

    def prepare_input(
        self, x: torch.Tensor | FP8BlockwiseTensor
    ) -> torch.Tensor | FP8BlockwiseTensor:
        return self.forward_impl.prepare_input(x)

    @overload
    def forward(
        self,
        x: torch.Tensor | FP8BlockwiseTensor,
        top_k_expert_scores: torch.Tensor,
        top_k_expert_indices: torch.Tensor | None,
        num_tokens_per_expert: torch.Tensor,
        token_drop_threshold: int | None = None,
        num_dropped_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        x: torch.Tensor,
        *,
        moe: MoE,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...

    def forward(
        self,
        x: torch.Tensor | FP8BlockwiseTensor,
        top_k_expert_scores: torch.Tensor | None = None,
        top_k_expert_indices: torch.Tensor | None = None,
        num_tokens_per_expert: torch.Tensor | None = None,
        token_drop_threshold: int | None = None,
        num_dropped_tokens: torch.Tensor | None = None,
        *,
        moe: MoE | None = None,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if moe is not None:
            assert isinstance(x, torch.Tensor)
            return self.forward_impl.forward_routed(self, moe, x, padding_mask)
        if top_k_expert_scores is None or num_tokens_per_expert is None:
            raise ValueError("Expert scores and token counts are required")
        return self.forward_impl.forward_dispatched(
            self,
            x,
            top_k_expert_scores,
            top_k_expert_indices,
            num_tokens_per_expert,
            token_drop_threshold,
            num_dropped_tokens,
        )

    def hf_conversion(self, ctx: HFConversionContext) -> Conversion:
        def projection(name: str, target: str) -> Conversion:
            weight = ctx.tensor(
                name,
                f"{target}.weight" if ctx.hf_format is HFFormat.LEGACY else target,
                forward_fn=lambda t: t.mT,
                backward_fn=lambda t: t.mT,
                shard_dim=2 if name == "down_proj" else 1,
            )
            if not self.config.bias:
                return weight
            return Combine(
                weight,
                ctx.tensor(
                    f"{name}_bias",
                    f"{target}.bias"
                    if ctx.hf_format is HFFormat.LEGACY
                    else f"{target}_bias",
                    shard_dim=1,
                ),
            )

        if ctx.hf_format is HFFormat.LEGACY:

            def expert_names(key: str) -> tuple[str, ...]:
                field = key.removeprefix(ctx.target_prefix + ".")
                return tuple(
                    ctx.target(f"{i}.{field}") for i in range(self.config.num_experts)
                )

            return Combine(
                *(
                    Split(projection(name, target), targets=expert_names)
                    for name, target in HF_PROJ_KEY_MAPPING.items()
                )
            )

        return Combine(
            Fuse(
                projection("up_proj", "gate_up_proj"),
                projection("gate_proj", "gate_up_proj"),
                dim=1,
            ),
            projection("down_proj", "down_proj"),
        )

    def transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, Optimizer2DParam]:
        if any(key.endswith("_proj_bias") for key in state_dict):
            raise ValueError("Expert biases must use the secondary optimizer")
        return {
            key: Optimizer2DParam(value, can_use_batched_operation=True)
            for key, value in state_dict.items()
        }

    def reverse_transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        return state_dict

    def shard_placement_fn(self, param: nn.Parameter) -> Shard:
        if (
            param is self.up_proj_bias
            or param is self.gate_proj_bias
            or param is self.down_proj_bias
        ):
            return Shard(1)
        return self.forward_impl.shard_placement_fn(self, param)


@attrs.define(slots=False)
class MoESwiGLUConfig(MoEMLPConfig):
    glu: GatedLinearUnitConfig = attrs.field(
        factory=lambda: GatedLinearUnitConfig(activation_fn="SiLU"),
        kw_only=True,
        validator=attrs.validators.instance_of(GatedLinearUnitConfig),
    )


@attrs.define(slots=False)
class SharedExpertGatedMLPConfig(GatedMLPConfigBase["SharedExpertGatedMLP"]):
    shared_expert_gate: bool = False

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        """Three MLP linears on all N tokens: 18N*dim*hidden_dim forward+backward.

        An enabled learned gate adds one dim->1 linear, costing 6N*dim.
        """
        total = super().flops_per_batch(sequence_lengths, precision=precision)
        if self.shared_expert_gate:
            total += flops.linear(
                sum(sequence_lengths), self.dim, 1, precision=precision
            )
        return total

    def build_module(self) -> SharedExpertGatedMLP:
        return SharedExpertGatedMLP(self)


@pp_module_factory(physical_resource="GPU", op_name="shared_expert_mlp")
class SharedExpertGatedMLP(GatedMLP):
    hf_prefix: ClassVar[str] = "shared_expert."
    config: SharedExpertGatedMLPConfig

    def __init__(self, config: SharedExpertGatedMLPConfig):
        super().__init__(config=config)
        if config.shared_expert_gate:
            self.shared_expert_gate = LinearWithResetParameters(
                config.dim,
                1,
                bias=config.bias,
            )

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        x: Float[torch.Tensor, "t {self.config.dim}"],
        /,
        *,
        padding_mask: Bool[torch.Tensor, " t"] | None = None,
    ) -> Float[torch.Tensor, "t {self.config.dim}"]:
        if self.config.shared_expert_gate:
            gated_shared_out = super().forward(x) * torch.nn.functional.sigmoid(
                self.shared_expert_gate(x)
            )

            self.save_activation_stat(
                "gated_shared_out", gated_shared_out, reduce_op=ReduceOp.ABSMAX
            )
            return gated_shared_out
        else:
            return super().forward(x)

    def _projections(self) -> dict[str, tuple[str, int]]:
        projections = {
            name: (self.hf_prefix + prefix, dim)
            for name, (prefix, dim) in super()._projections().items()
        }
        if self.config.shared_expert_gate:
            projections["shared_expert_gate"] = ("shared_expert_gate", 1)
        return projections


@attrs.define(slots=False)
class SharedExpertSwiGLUConfig(SharedExpertGatedMLPConfig):
    glu: GatedLinearUnitConfig = attrs.field(
        factory=lambda: GatedLinearUnitConfig(activation_fn="SiLU"),
        kw_only=True,
        validator=attrs.validators.instance_of(GatedLinearUnitConfig),
    )
