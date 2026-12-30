from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from ydt_core.adapters import get_model_state_dict, set_model_state_dict

from ydt_rl.config import ReferenceConfig, RuntimeConfig, snapshot_config, validate_config
from ydt_rl.contracts import EntropyMode
from ydt_rl.model.factory import build_distributed_policy_model
from ydt_rl.offload import move_model, reshard_fsdp_model
from ydt_rl.policy import compute_policy_log_probs
from ydt_rl.policy.forward import forward_microbatch
from ydt_rl.policy.logprobs.fused import LogProbs
from ydt_rl.utils import policy_mode

if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh
    from ydt_core.distributed.parallel_dims import ParallelDims

    from ydt_rl.batch import PolicyBatch
    from ydt_rl.batch.builders import LMBatchBuilder
    from ydt_rl.contracts import PolicyOutput
    from ydt_rl.model.registry import PolicyModel
    from ydt_rl.topology import Topology


@dataclass
class ReferencePolicy:
    config: ReferenceConfig
    topology: Topology
    model: PolicyModel
    parallel_dims: ParallelDims | None
    lm_batch_builder: LMBatchBuilder
    fused_log_probs: LogProbs

    @classmethod
    def build(
        cls,
        config: ReferenceConfig,
        topology: Topology,
        *,
        fused_lm_head_impl: str = "fused_entropy",
    ) -> ReferencePolicy:
        runtime_config = snapshot_config(RuntimeConfig(reference=config))
        validate_config(runtime_config, topology)
        reference_config = runtime_config.reference
        assert reference_config is not None
        fused_log_probs = LogProbs(impl=fused_lm_head_impl)
        built = build_distributed_policy_model(
            reference_config.model.local_path,
            reference_config.optimizations,
            topology,
            router_replay=False,
        )
        return cls(
            config=reference_config,
            topology=topology,
            model=built.model,
            parallel_dims=built.parallel_dims,
            lm_batch_builder=built.lm_batch_builder,
            fused_log_probs=fused_log_probs,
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

    def load(self) -> None:
        if self.config.parameter_offload:
            move_model(self.model, self.topology.device)

    def offload(self) -> None:
        if self.config.parameter_offload:
            move_model(self.model, "cpu")

    def state_dict(self) -> dict[str, Any]:
        return {"model": get_model_state_dict(self.model)}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        set_model_state_dict(self.model, state_dict["model"])

    def forward(
        self,
        batch: PolicyBatch,
        *,
        temperature: float,
        entropy: EntropyMode = EntropyMode.NONE,
        training: bool = False,
    ) -> PolicyOutput:
        if training or entropy == EntropyMode.LOSS:
            raise ValueError("Reference policy is inference-only")
        self.fused_log_probs.configure(temperature=temperature, entropy=entropy)
        with policy_mode(self.model, training=False), torch.no_grad():
            try:
                return forward_microbatch(
                    self.model,
                    batch,
                    logprobs=self.fused_log_probs,
                    lm_batch_builder=self.lm_batch_builder,
                    expert_parallel_group=self.expert_parallel_group,
                    cp_mesh=self.cp_mesh,
                )
            finally:
                reshard_fsdp_model(self.model)

    def compute_log_probs(
        self,
        batch: PolicyBatch,
        *,
        temperature: float,
        calculate_entropy: bool = False,
    ) -> PolicyOutput:
        self.fused_log_probs.configure(
            temperature=temperature,
            entropy=EntropyMode.METRIC if calculate_entropy else EntropyMode.NONE,
        )
        with policy_mode(self.model, training=False):
            with torch.no_grad():
                output = compute_policy_log_probs(
                    self.model,
                    batch,
                    logprobs=self.fused_log_probs,
                    microbatch=self.config.microbatch,
                    lm_batch_builder=self.lm_batch_builder,
                    data_parallel_group=self.data_parallel_group,
                    expert_parallel_group=self.expert_parallel_group,
                    cp_mesh=self.cp_mesh,
                )
            # Core keeps final/root FSDP groups unsharded after forward for backward reuse.
            # Inference has no backward pass, so explicitly restore their sharded layout.
            reshard_fsdp_model(self.model)
            return output
