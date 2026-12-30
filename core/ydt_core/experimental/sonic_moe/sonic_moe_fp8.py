"""YDT parameter, checkpoint and FSDP adaptation for Sonic MXFP8."""

from functools import cache
from typing import TYPE_CHECKING, cast

import torch
from torch.distributed.tensor import DTensor

from ydt_core.device import is_hopper
from ydt_core.experimental.sonic_moe._backend.runtime.fp8_tensor import (
    FP8BlockwiseTensor as SonicFP8BlockwiseTensor,
)
from ydt_core.experimental.sonic_moe._backend.runtime.fp8_tensor import (
    from_weight_payload,
)
from ydt_core.experimental.sonic_moe._backend.runtime.local import (
    forward as sonic_moe_forward,
)
from ydt_core.experimental.sonic_moe.sonic_moe_bf16 import SonicMoEForwardImplBase
from ydt_core.fp8 import Float8Config
from ydt_core.fp8.fsdp_utils import WeightWithDynamicFloat8CastTensor
from ydt_core.fp8.tensor import WEIGHT_QUANT_SIZE, FP8BlockwiseTensor
from ydt_core.logging.metrics.metric import ReduceOp
from ydt_core.nn.initialization import initialize_tensor_normal
from ydt_core.nn.modules.mlp import GatedLinearUnitConfig
from ydt_core.nn.modules.moe import MoE, MoEForwardImplBase
from ydt_core.nn.modules.moe.experts import FP8ForwardImpl, MoEMLP

if TYPE_CHECKING:
    from .sonic_moe_fp8_ep import SonicMoEExpertParallel


@cache
def _check_sonic_moe_supported() -> None:
    if not is_hopper():
        raise ValueError("sonic-moe FP8 requires an SM90/Hopper CUDA device")


def _as_sonic_weight(weight: torch.Tensor) -> SonicFP8BlockwiseTensor:
    if isinstance(weight, DTensor):
        weight = weight.to_local()
    if isinstance(weight, FP8BlockwiseTensor):
        payload = weight
    else:
        with torch.no_grad():
            payload = FP8BlockwiseTensor.to_weights(weight.detach())
    return from_weight_payload(weight, payload._data, payload._scale)


class SonicMoEFP8ForwardImpl(SonicMoEForwardImplBase, FP8ForwardImpl):
    def reset_parameters(self, module: MoEMLP) -> None:
        up_gate_proj = cast("torch.Tensor", module.up_gate_proj)
        initialize_tensor_normal(
            up_gate_proj, std=module.config.initialization.input_std
        )
        initialize_tensor_normal(
            module.down_proj, std=module.config.initialization.output_std
        )

    _ep_forward: "SonicMoEExpertParallel | None" = None

    def forward_routed(
        self,
        experts: MoEMLP,
        module: MoE,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        experts._assert_fp8_weights_gathered(("up_gate_proj", "down_proj"))
        if module.ep_mesh is not None:
            if self._ep_forward is None:
                from .sonic_moe_fp8_ep import SonicMoEExpertParallel  # noqa: PLC0415

                self._ep_forward = SonicMoEExpertParallel()
            return self._ep_forward(module, x, padding_mask)
        up_gate_proj = cast("torch.Tensor", module.experts.up_gate_proj)
        up_gate_proj_fp8 = _as_sonic_weight(up_gate_proj)
        down_proj_fp8 = _as_sonic_weight(module.experts.down_proj)
        module.router.save_activation_stat("input", x, ReduceOp.ABSMAX)
        logits = module.router.compute_router_logits(x)
        module.router.save_activation_stat("scores", logits, ReduceOp.ABSMAX)
        out, scores, counts = sonic_moe_forward(
            x,
            logits,
            up_gate_proj_fp8,
            down_proj_fp8,
            module.config.top_k,
            padding_mask,
        )
        module.experts.save_activation_stat("unpermute_out", out, ReduceOp.ABSMAX)
        if module.config.shared_expert is not None:
            out = out + module.shared_expert(x)
        return out, scores, counts


def apply_sonic_moe_mlp_float8(module: MoEMLP, config: Float8Config) -> None:
    """Install the experimental Sonic-MoE parameter layout and forward path."""
    if type(module) is not MoEMLP:
        raise ValueError("Sonic FP8 conversion requires an unwrapped MoEMLP")
    if module.config.glu != GatedLinearUnitConfig(activation_fn="SiLU"):
        raise ValueError("sonic-moe FP8 only supports SiLU experts")
    if module.up_proj.requires_grad != module.gate_proj.requires_grad:
        raise ValueError("Sonic-MoE requires matching up/gate requires_grad")
    up_gate_proj: torch.Tensor = torch.stack(
        (module.up_proj.detach(), module.gate_proj.detach()), dim=2
    ).flatten(1, 2)
    module.up_gate_proj = torch.nn.Parameter(
        up_gate_proj.contiguous(), requires_grad=module.up_proj.requires_grad
    )
    del module.up_proj
    del module.gate_proj
    if config.quant_all_gather:
        up_gate_proj = module.up_gate_proj
        module.up_gate_proj = torch.nn.Parameter(
            WeightWithDynamicFloat8CastTensor(
                up_gate_proj.detach(),
                block_size=WEIGHT_QUANT_SIZE,
                dtype=torch.float8_e4m3fn,
            ),
            requires_grad=up_gate_proj.requires_grad,
        )
    module.forward_impl = SonicMoEFP8ForwardImpl()


class SonicMoEForwardImpl(MoEForwardImplBase):
    def __call__(
        self,
        module: MoE,
        x: torch.Tensor,
        *,
        padding_mask: torch.Tensor | None,
        routed_expert_ids: torch.Tensor | None,
        replay_token_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _check_sonic_moe_supported()

        if routed_expert_ids is not None or replay_token_mask is not None:
            raise ValueError("sonic-moe does not support routing replay")
        out, scores, counts = module.experts(x, moe=module, padding_mask=padding_mask)
        module.save_activation_stat("output", out, ReduceOp.ABSMAX)
        return out, scores, counts


def apply_sonic_moe_float8(
    module: MoE,
    config: Float8Config,
) -> None:
    """Install the complete experimental Sonic MoE routing boundary."""
    if module.ep_mesh is not None:
        raise ValueError("sonic-moe FP8 must be applied before expert parallelism")
    router_config = module.router.config
    if router_config.gating != "softmax":
        raise ValueError("sonic-moe FP8 only supports softmax routing")
    if router_config.bias_correction:
        raise ValueError("sonic-moe FP8 does not support router bias correction")
    if router_config.bias:
        raise ValueError("sonic-moe FP8 does not support router linear bias")
    if module.experts.config.glu != GatedLinearUnitConfig(activation_fn="SiLU"):
        raise ValueError("sonic-moe FP8 only supports SiLU experts")
    if module.config.dim % 128 != 0:
        raise ValueError("sonic-moe FP8 requires the model dimension divisible by 128")
    if module.experts.config.hidden_dim % 128 != 0:
        raise ValueError(
            "sonic-moe FP8 requires the expert hidden dimension divisible by 128"
        )
    apply_sonic_moe_mlp_float8(module.experts, config)
    module.forward_impl = SonicMoEForwardImpl()
