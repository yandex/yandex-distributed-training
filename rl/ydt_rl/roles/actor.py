from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import torch
import ya_fsdp
from torch.distributed.checkpoint.state_dict import StateDictOptions
from ydt_core.adapters import (
    ModelWithModuleFqnToIndexMapping,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from ydt_core.distributed.clip_grad import clip_grad_norm_
from ydt_core.nn.modules import register_optimizer_step_post_hooks

from ydt_rl.batch import build_actor_update_inputs, partition_policy_batch
from ydt_rl.config import ActorConfig, RuntimeConfig, snapshot_config, validate_config
from ydt_rl.contracts import (
    ActorAccumulationContext,
    ActorLossCallback,
    ActorLossResult,
    ActorMicrobatchMetrics,
    ActorOptimizerStep,
    ActorUpdateRequest,
    ActorUpdateResult,
    EntropyMode,
    LossBatch,
    PolicyOutput,
)
from ydt_rl.metrics import Metrics
from ydt_rl.model.factory import build_distributed_policy_model
from ydt_rl.offload import move_model, move_optimizer_state, reshard_fsdp_model
from ydt_rl.offload.pinned import pinned_allocated_bytes, pinned_empty_like
from ydt_rl.policy import compute_policy_log_probs, forward_microbatch
from ydt_rl.policy.logprobs.fused import LogProbs
from ydt_rl.staging import iter_hf_state_dict_by_stage
from ydt_rl.utils import policy_mode

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from torch.distributed.device_mesh import DeviceMesh
    from ydt_core.distributed.parallel_dims import ParallelDims
    from ydt_core.lr_scheduler import LambdaLRGroup

    from ydt_rl.batch import PolicyBatch
    from ydt_rl.batch.builders import LMBatchBuilder
    from ydt_rl.config import MicrobatchConfig
    from ydt_rl.model.registry import PolicyModel
    from ydt_rl.offload.optimizer import OptimizerHostBuffers
    from ydt_rl.topology import Topology


def _detached_metrics(
    metrics: Mapping[str, float | torch.Tensor],
) -> dict[str, float | torch.Tensor]:
    detached: dict[str, float | torch.Tensor] = {}
    for name, value in metrics.items():
        if not isinstance(value, torch.Tensor):
            detached[name] = value
        elif value.numel() == 1:
            detached[name] = float(value.detach().item())
        else:
            detached[name] = value.detach().to(device="cpu", copy=True)
    return detached


@dataclass
class ActorPolicy:
    config: ActorConfig
    topology: Topology
    model: PolicyModel
    parallel_dims: ParallelDims | None
    lm_batch_builder: LMBatchBuilder
    fused_log_probs: LogProbs
    optimizers: tuple[torch.optim.Optimizer, ...]
    lr_scheduler: LambdaLRGroup
    optimizer_host_buffers: dict[torch.optim.Optimizer, OptimizerHostBuffers] = field(default_factory=dict)
    metrics: Metrics = field(default_factory=Metrics)

    @property
    def optimizer(self) -> torch.optim.Optimizer:
        return self.optimizers[0]

    @property
    def _optimizer_checkpoint_key(self) -> str:
        return "optimizer" if len(self.optimizers) == 1 else "paired_optimizer"

    @classmethod
    def build(
        cls,
        config: ActorConfig,
        topology: Topology,
        *,
        fused_lm_head_impl: str = "fused_entropy",
        metrics: Metrics | None = None,
    ) -> ActorPolicy:
        runtime_config = snapshot_config(RuntimeConfig(actor=config))
        validate_config(runtime_config, topology)
        actor_config = runtime_config.actor
        assert actor_config is not None
        fused_log_probs = LogProbs(impl=fused_lm_head_impl)
        built = build_distributed_policy_model(
            actor_config.model.local_path,
            actor_config.optimizations,
            topology,
            router_replay=actor_config.router_replay,
            mtp=actor_config.mtp,
        )
        fsdp_group = (
            built.parallel_dims.meshes["fsdp"].get_group()
            if built.parallel_dims is not None and built.parallel_dims.fsdp_enabled
            else None
        )
        optimizers = actor_config.optimizer.build_optimizers(
            built.model,
            process_group=fsdp_group,
        )
        register_optimizer_step_post_hooks(
            optimizers[-1],
            built.model,
            process_group=fsdp_group,
        )
        lr_scheduler = actor_config.scheduler.build_lr_scheduler_group(
            optimizers,
            total_steps=actor_config.scheduler_total_steps,
        )
        return cls(
            config=actor_config,
            topology=topology,
            model=built.model,
            parallel_dims=built.parallel_dims,
            lm_batch_builder=built.lm_batch_builder,
            fused_log_probs=fused_log_probs,
            optimizers=tuple(optimizers),
            lr_scheduler=lr_scheduler,
            metrics=metrics if metrics is not None else Metrics(),
        )

    @property
    def data_parallel_group(self) -> torch.distributed.ProcessGroup | None:
        if self.parallel_dims is None:
            return None
        dp_mesh = self.parallel_dims.meshes.get("dp")
        return dp_mesh.get_group() if dp_mesh is not None else None

    @property
    def expert_parallel_group(self) -> torch.distributed.ProcessGroup | None:
        if self.parallel_dims is None:
            return None
        ep_mesh = self.parallel_dims.meshes.get("ep")
        return ep_mesh.get_group() if ep_mesh is not None else None

    @property
    def cp_mesh(self) -> DeviceMesh | None:
        if self.parallel_dims is None:
            return None
        return self.parallel_dims.meshes.get("cp")

    def load_model(self) -> None:
        if self.config.parameter_offload:
            with self.metrics.measure("param_onload"):
                move_model(self.model, self.topology.device)

    def offload_model(self) -> None:
        if self.config.parameter_offload:
            factory = (
                ya_fsdp.use_host_buffer_factory(pinned_empty_like)
                if self.config.pinned_offload
                else nullcontext()
            )
            with factory, self.metrics.measure("param_offload"):
                move_model(self.model, "cpu")
        elif self.config.optimizer_offload:
            reshard_fsdp_model(self.model)

    def load_optimizer(self) -> None:
        # A no-op for state that is already on the device.
        if self.config.optimizer_offload:
            with self.metrics.measure("optimizer_onload"):
                for optimizer in self.optimizers:
                    move_optimizer_state(optimizer, self.topology.device)

    def offload_optimizer(self) -> None:
        if self.config.optimizer_offload:
            with self.metrics.measure("optimizer_offload"):
                for optimizer in self.optimizers:
                    move_optimizer_state(
                        optimizer,
                        "cpu",
                        self.optimizer_host_buffers.setdefault(optimizer, {}),
                        pinned=self.config.pinned_offload,
                    )
        self.metrics.record("pinned_allocated_bytes", pinned_allocated_bytes())

    def state_dict(self) -> dict[str, Any]:
        return {
            "model": get_model_state_dict(self.model),
            self._optimizer_checkpoint_key: get_optimizer_state_dict(
                self.model,
                self.optimizers,
                options=StateDictOptions(flatten_optimizer_state_dict=True),
            ),
            "lr_scheduler": self.lr_scheduler.state_dict(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        set_model_state_dict(self.model, state_dict["model"])
        set_optimizer_state_dict(
            self.model,
            self.optimizers,
            state_dict[self._optimizer_checkpoint_key],
            options=StateDictOptions(flatten_optimizer_state_dict=True),
        )
        self.lr_scheduler.load_state_dict(state_dict["lr_scheduler"])

    def iter_hf_weights(self, dtype: torch.dtype | None = None) -> Iterator[tuple[str, torch.Tensor]]:
        model = cast("ModelWithModuleFqnToIndexMapping", self.model)
        # include_buffers=True is required for correctness, not completeness, some parameters
        # without it are not passed to vllm and trainer/rollout silently disagree
        for _stage_index, hf_stage in iter_hf_state_dict_by_stage(
            model,
            device=self.topology.device,
            dtype=dtype,
            include_buffers=True,
        ):
            for name, tensor in hf_stage.items():
                yield name, tensor
                del tensor
            del hf_stage
            del _stage_index

    def compute_log_probs(
        self,
        batch: PolicyBatch,
        *,
        temperature: float,
        calculate_entropy: bool = False,
        microbatch: MicrobatchConfig | None = None,
    ) -> PolicyOutput:
        self.fused_log_probs.configure(
            temperature=temperature,
            entropy=EntropyMode.METRIC if calculate_entropy else EntropyMode.NONE,
        )
        with policy_mode(self.model, training=False), torch.no_grad():
            output = compute_policy_log_probs(
                self.model,
                batch,
                logprobs=self.fused_log_probs,
                microbatch=microbatch if microbatch is not None else self.config.microbatch,
                lm_batch_builder=self.lm_batch_builder,
                data_parallel_group=self.data_parallel_group,
                expert_parallel_group=self.expert_parallel_group,
                cp_mesh=self.cp_mesh,
            )
            # Core keeps final/root FSDP groups unsharded after forward for backward reuse.
            # Inference has no backward pass, so explicitly restore their sharded layout.
            reshard_fsdp_model(self.model)
            return output

    def _call_loss_callback(
        self,
        callback: ActorLossCallback,
        output: PolicyOutput,
        loss_batch: LossBatch,
        accumulation: ActorAccumulationContext,
    ) -> tuple[ActorLossResult, dict[str, float | torch.Tensor]]:
        candidate = callback(output, loss_batch, accumulation)
        if not isinstance(candidate, ActorLossResult):
            raise TypeError(f"actor loss callback must return ActorLossResult, got {type(candidate)!r}")
        return candidate, _detached_metrics(candidate.metrics)

    def optimizer_zero_grad(self) -> None:
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=True)

    def forward(
        self,
        batch: PolicyBatch,
        *,
        temperature: float,
        entropy: EntropyMode = EntropyMode.NONE,
        training: bool = True,
    ) -> PolicyOutput:
        self.fused_log_probs.configure(temperature=temperature, entropy=entropy)
        with policy_mode(self.model, training=training), torch.set_grad_enabled(training):
            try:
                return forward_microbatch(
                    self.model,
                    batch,
                    logprobs=self.fused_log_probs,
                    lm_batch_builder=self.lm_batch_builder,
                    expert_parallel_group=self.expert_parallel_group,
                    cp_mesh=self.cp_mesh,
                    compute_mtp_loss=training and self.config.mtp is not None and self.config.mtp.train,
                )
            finally:
                if not training:
                    reshard_fsdp_model(self.model)

    def optimizer_step(self) -> float:
        grad_norm = clip_grad_norm_(self.model.parameters(), max_norm=self.config.max_grad_norm)
        if not torch.isfinite(grad_norm).all():
            raise RuntimeError(f"non-finite actor gradient norm: {grad_norm}")
        self.load_optimizer()
        for optimizer in self.optimizers:
            optimizer.step()
        return float(grad_norm.item())

    def lr_scheduler_step(self) -> float:
        self.lr_scheduler.step()
        return float(self.lr_scheduler.get_last_lr()[0])

    def forward_backward(
        self,
        step: ActorOptimizerStep,
        callback: ActorLossCallback,
        *,
        temperature: float,
        entropy: EntropyMode = EntropyMode.NONE,
    ) -> tuple[ActorMicrobatchMetrics, ...]:
        self.fused_log_probs.configure(temperature=temperature, entropy=entropy)
        microbatch_metrics: list[ActorMicrobatchMetrics] = []
        with policy_mode(self.model, training=True):
            partition = partition_policy_batch(
                step.policy_batch,
                self.config.microbatch,
                data_parallel_group=self.data_parallel_group,
            )
            update_inputs = build_actor_update_inputs(partition, step.loss_batch)
            for update_input in update_inputs:
                output = forward_microbatch(
                    self.model,
                    update_input.policy_batch,
                    logprobs=self.fused_log_probs,
                    lm_batch_builder=self.lm_batch_builder,
                    expert_parallel_group=self.expert_parallel_group,
                    cp_mesh=self.cp_mesh,
                    compute_mtp_loss=self.config.mtp is not None and self.config.mtp.train,
                )
                accumulation = ActorAccumulationContext(
                    microbatch_samples=update_input.policy_batch.batch_size,
                    mini_batch_samples=step.policy_batch.batch_size,
                    microbatch_count=len(update_inputs),
                )
                loss_result, metrics = self._call_loss_callback(
                    callback,
                    output,
                    update_input.loss_batch,
                    accumulation,
                )
                (loss_result.loss * loss_result.backward_scale).backward()
                microbatch_metrics.append(
                    ActorMicrobatchMetrics(
                        metrics=metrics,
                        sample_count=update_input.policy_batch.batch_size,
                        backward_scale=loss_result.backward_scale,
                    )
                )
        return tuple(microbatch_metrics)

    def update(
        self,
        request: ActorUpdateRequest,
        callback: ActorLossCallback,
    ) -> ActorUpdateResult:
        learning_rates = tuple(float(optimizer.param_groups[0]["lr"]) for optimizer in self.optimizers)
        microbatch_metrics: list[ActorMicrobatchMetrics] = []
        gradient_norms: list[float] = []
        for step in request.steps:
            self.optimizer_zero_grad()
            microbatch_metrics.extend(
                self.forward_backward(
                    step, callback, temperature=request.temperature, entropy=request.entropy
                )
            )
            gradient_norms.append(self.optimizer_step())
            self.optimizer_zero_grad()
        if not gradient_norms:
            raise ValueError("actor update must contain at least one optimizer step")
        self.lr_scheduler_step()
        return ActorUpdateResult(
            microbatch_metrics=tuple(microbatch_metrics),
            gradient_norms=tuple(gradient_norms),
            optimizer_steps=len(gradient_norms),
            scheduler_advanced=True,
            optimizer_step_learning_rates=learning_rates,
        )
