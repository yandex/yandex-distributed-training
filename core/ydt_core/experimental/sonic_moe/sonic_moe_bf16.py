"""Sonic-MoE BF16 experts and native token-choice routing."""

from functools import cache
from typing import cast

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.placement_types import Shard

from ydt_core.conversion import (
    CanonicalConversionContext,
    Combine,
    Conversion,
    Split,
)
from ydt_core.device import has_cuda_capability
from ydt_core.fp8.tensor import FP8BlockwiseTensor
from ydt_core.logging.metrics.metric import ReduceOp
from ydt_core.nn.initialization import initialize_tensor_normal
from ydt_core.nn.modules.mlp import GatedLinearUnitConfig
from ydt_core.nn.modules.moe import MoE, MoEForwardImplBase
from ydt_core.nn.modules.moe.experts import BF16ForwardImpl, ForwardImplBase, MoEMLP
from ydt_core.nn.modules.moe.router import sum_router_scores

_BF16_ALIGNMENT = 8


@cache
def _check_sonic_moe_supported() -> None:
    if not has_cuda_capability(9, 0):
        raise ValueError("sonic-moe requires an SM90 or newer CUDA device")


class SonicMoEForwardImplBase(ForwardImplBase):
    def canonical_conversion(self, ctx: CanonicalConversionContext) -> Conversion:
        # Stack up/gate last so flattening [E, D, H, 2] on import stays a view.
        packed = ctx.tensor(
            "up_gate_proj",
            forward_fn=lambda t: torch.unflatten(t.mT, 2, (-1, 2)),
            backward_fn=lambda t: t.flatten(2, 3).mT,
            shard_dim=2,
        )
        return Combine(
            Split(
                packed,
                targets=lambda _: (ctx.target("up_proj"), ctx.target("gate_proj")),
                dim=3,
            ),
            ctx.tensor(
                "down_proj",
                forward_fn=lambda t: t.mT,
                backward_fn=lambda t: t.mT,
                shard_dim=1,
            ),
        )

    def shard_placement_fn(self, module: MoEMLP, param: nn.Parameter) -> Shard:
        return {
            module.up_gate_proj: Shard(1),
            module.down_proj: Shard(2),
        }.get(param, Shard(0))


class SonicMoEBF16ExpertForwardImpl(SonicMoEForwardImplBase, BF16ForwardImpl):
    def reset_parameters(self, module: MoEMLP) -> None:
        initialize_tensor_normal(
            cast("torch.Tensor", module.up_gate_proj),
            std=module.config.initialization.input_std,
        )
        initialize_tensor_normal(
            module.down_proj, std=module.config.initialization.output_std
        )

    def prepare_input(
        self, x: torch.Tensor | FP8BlockwiseTensor
    ) -> torch.Tensor | FP8BlockwiseTensor:
        raise RuntimeError("Sonic BF16 experts must be called through the complete MoE")


class SonicMoEBF16ForwardImpl(MoEForwardImplBase):
    @staticmethod
    def validate_ep() -> None:
        raise ValueError("Sonic-MoE does not support expert parallelism")

    # Sonic's eager autograd implementation cannot be traced by Dynamo.
    @torch.compiler.disable  # type: ignore[misc]
    def __call__(
        self,
        module: MoE,
        x: torch.Tensor,
        *,
        padding_mask: torch.Tensor | None,
        routed_expert_ids: torch.Tensor | None,
        replay_token_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from sonicmoe.functional import (  # type: ignore[import-untyped]  # noqa: PLC0415
            TC_Softmax_Topk_Router_Function,
            moe_TC_softmax_topk_layer,
        )

        _check_sonic_moe_supported()

        if routed_expert_ids is not None or replay_token_mask is not None:
            raise ValueError("sonic-moe does not support routing replay")
        up_gate_proj = cast("torch.Tensor", module.experts.up_gate_proj)
        weights = [
            module.router.gate.weight,
            up_gate_proj,
            module.experts.down_proj,
        ]
        router, up_gate_proj, down = [
            weight.to_local() if isinstance(weight, DTensor) else weight
            for weight in weights
        ]
        if x.dtype != torch.bfloat16 or any(
            weight.dtype != torch.bfloat16 for weight in (router, up_gate_proj, down)
        ):
            raise ValueError("sonic-moe requires BF16 inputs and weights")
        w1 = up_gate_proj.permute(1, 2, 0)
        w2 = down.permute(1, 2, 0)
        module.router.save_activation_stat("input", x, ReduceOp.ABSMAX)
        out, logits, counts = moe_TC_softmax_topk_layer(
            x.contiguous(),
            router,
            w1,
            None,
            w2,
            None,
            module.config.top_k,
            torch.cuda.current_stream(x.device).cuda_stream,
            activation_type="swiglu",
            is_inference_mode_enabled=not torch.is_grad_enabled(),
            is_softmax_over_topk=True,
            norm_topk_probs=False,
            concat_layout=False,
        )
        module.router.save_activation_stat("scores", logits, ReduceOp.ABSMAX)
        expert_score_sums = sum_router_scores(
            logits.float().softmax(dim=-1), padding_mask
        )
        if padding_mask is not None:
            # Use Sonic's own selection for masked counts, including tie-breaking.
            with torch.no_grad():
                _, indices = TC_Softmax_Topk_Router_Function.apply(
                    logits, module.config.num_experts, module.config.top_k, True, False
                )
                counts = torch.zeros_like(counts).scatter_add_(
                    0,
                    indices.flatten().long(),
                    (~padding_mask)
                    .to(counts.dtype)
                    .unsqueeze(1)
                    .expand_as(indices)
                    .flatten(),
                )
        module.experts.save_activation_stat("down", out, ReduceOp.ABSMAX)
        module.experts.save_activation_stat("unpermute_out", out, ReduceOp.ABSMAX)
        if module.config.shared_expert is not None:
            out = out + module.shared_expert(x)
        module.save_activation_stat("output", out, ReduceOp.ABSMAX)
        return out, expert_score_sums, counts


def apply_sonic_moe_bf16(module: MoE) -> None:
    if module.experts.config.bias:
        raise ValueError("sonic-moe does not support expert biases")
    if module.ep_mesh is not None:
        raise ValueError("sonic-moe does not support expert parallelism")
    if not isinstance(module.experts.forward_impl, BF16ForwardImpl):
        raise ValueError("sonic-moe requires unquantized experts")
    if module.router.config.gating != "softmax":
        raise ValueError("sonic-moe only supports softmax routing")
    if module.router.config.bias_correction or module.router.gate.bias is not None:
        raise ValueError("sonic-moe does not support router bias")
    if module.router.config.router_dtype is not None:
        raise ValueError("sonic-moe requires the native BF16 router projection")
    if module.experts.config.glu != GatedLinearUnitConfig(activation_fn="SiLU"):
        raise ValueError("sonic-moe only supports unmodified SiLU experts")
    if (
        module.config.dim % _BF16_ALIGNMENT
        or module.experts.config.hidden_dim % _BF16_ALIGNMENT
    ):
        raise ValueError("sonic-moe requires dimensions divisible by 8")
    experts = module.experts
    if experts.up_proj.requires_grad != experts.gate_proj.requires_grad:
        raise ValueError("Sonic-MoE requires matching up/gate requires_grad")
    up_gate_proj = torch.stack(
        (experts.up_proj.detach().mT, experts.gate_proj.detach().mT), dim=2
    ).flatten(1, 2)
    experts.up_gate_proj = torch.nn.Parameter(
        up_gate_proj.contiguous(), requires_grad=experts.up_proj.requires_grad
    )
    del experts.up_proj
    del experts.gate_proj
    experts.down_proj = torch.nn.Parameter(
        experts.down_proj.detach().mT.contiguous(),
        requires_grad=experts.down_proj.requires_grad,
    )
    experts.forward_impl = SonicMoEBF16ExpertForwardImpl()
    module.forward_impl = SonicMoEBF16ForwardImpl()
