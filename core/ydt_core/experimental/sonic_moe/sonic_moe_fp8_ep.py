"""YDT module hooks around Sonic's expert-parallel runtime."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from torch.distributed.tensor import DTensor

from ydt_core.experimental.sonic_moe._backend.runtime.expert_parallel import (
    ExpertParallelRuntime,
)
from ydt_core.experimental.sonic_moe.sonic_moe_fp8 import _as_sonic_weight
from ydt_core.logging.metrics.metric import ReduceOp
from ydt_core.nn.modules.mlp import GatedLinearUnitConfig

if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh

    from ydt_core.distributed.expert_parallel.all_gather import AllGatherTokenDispatcher
    from ydt_core.experimental.sonic_moe._backend.runtime.expert_parallel import (
        SharedExpertForwardState,
    )
    from ydt_core.nn.modules.moe import MoE


class SonicMoEExpertParallel:
    def __init__(self) -> None:
        self.runtime = ExpertParallelRuntime()

    @staticmethod
    def _can_use_green_shared_expert(module: MoE, x: torch.Tensor) -> bool:
        if module.config.shared_expert is None:
            return False
        shared_expert = module.shared_expert
        projections = [
            shared_expert.up_proj,
            shared_expert.gate_proj,
            shared_expert.down_proj,
        ]
        shared_gate = getattr(shared_expert, "shared_expert_gate", None)
        if shared_gate is not None:
            projections.append(shared_gate)
        weights = [projection.weight for projection in projections]
        return (
            shared_expert.config.glu == GatedLinearUnitConfig(activation_fn="SiLU")
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and all(projection.bias is None for projection in projections)
            and all(
                not isinstance(weight, DTensor)
                and weight.dtype == torch.bfloat16
                and weight.device == x.device
                and weight.is_contiguous()
                for weight in weights
            )
        )

    def __call__(
        self,
        module: MoE,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from ydt_core.experimental.sonic_moe._backend.runtime.expert_parallel import (  # noqa: PLC0415
            expert_forward,
        )

        dispatcher = cast("AllGatherTokenDispatcher", module.token_dispatcher)
        ep_mesh = cast("DeviceMesh", module.ep_mesh)
        group = ep_mesh.get_group()
        gathered_x = self.runtime.begin_dispatch(x, group)
        module.router.save_activation_stat("input", x, ReduceOp.ABSMAX)
        logits = module.router.compute_router_logits(x)
        module.router.save_activation_stat("scores", logits, ReduceOp.ABSMAX)
        retained_scores, scores, counts, metadata = self.runtime.route(
            logits,
            module.config.top_k,
            group,
            ep_mesh.get_local_rank() * dispatcher.num_local_experts,
            dispatcher.num_local_experts,
            dispatcher.token_drop_capacity_factor,
            padding_mask,
            module.experts.activation_stats_enabled,
        )
        weights = (
            _as_sonic_weight(cast("torch.Tensor", module.experts.up_gate_proj)),
            _as_sonic_weight(module.experts.down_proj),
        )
        out: torch.Tensor = expert_forward(
            gathered_x, retained_scores, metadata, *weights
        )
        if metadata.num_dropped_tokens is not None:
            module.experts.save_activation_stat(
                "num_dropped_tokens", metadata.num_dropped_tokens, ReduceOp.AVG
            )
        module.experts.save_activation_stat("unpermute_out", out, ReduceOp.ABSMAX)
        if self._can_use_green_shared_expert(module, x):
            shared_expert = module.shared_expert
            shared_gate = getattr(shared_expert, "shared_expert_gate", None)

            def record_shared_stats(state: SharedExpertForwardState) -> None:
                save = shared_expert.save_activation_stat
                save("input", x, ReduceOp.ABSMAX)
                save("up", state.up, ReduceOp.ABSMAX)
                save("gate", state.gate, ReduceOp.ABSMAX)
                save("gated_up", state.hidden, ReduceOp.ABSMAX)
                save("down", state.raw_output, ReduceOp.ABSMAX)
                if state.gate_value is not None:
                    save("gated_shared_out", state.output, ReduceOp.ABSMAX)

            out = self.runtime.combine(
                out,
                metadata,
                group,
                weights,
                record_shared_stats=record_shared_stats
                if shared_expert.activation_stats_enabled
                else None,
                x=x,
                up_weight=shared_expert.up_proj.weight,
                gate_weight=shared_expert.gate_proj.weight,
                down_weight=shared_expert.down_proj.weight,
                shared_gate_weight=(
                    shared_gate.weight if shared_gate is not None else None
                ),
            )
        else:
            out = self.runtime.combine(out, metadata, group, weights)
            if module.config.shared_expert is not None:
                out = out + module.shared_expert(x)
        return out, scores, counts
