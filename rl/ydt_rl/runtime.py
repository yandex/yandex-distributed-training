"""VERL-free aggregate over optional actor and reference policies."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ydt_rl.checkpoint import HFModelLoader
from ydt_rl.config import snapshot_config, validate_config
from ydt_rl.roles import ActorPolicy, ReferencePolicy

if TYPE_CHECKING:
    from collections.abc import Iterator

    import torch

    from ydt_rl.batch import PolicyBatch
    from ydt_rl.config import MicrobatchConfig, RuntimeConfig
    from ydt_rl.contracts import ActorLossCallback, ActorUpdateRequest, ActorUpdateResult, PolicyOutput
    from ydt_rl.metrics import Metrics
    from ydt_rl.topology import Topology


class PolicyRuntime:
    def __init__(
        self,
        *,
        config: RuntimeConfig,
        topology: Topology,
        actor: ActorPolicy | None,
        reference: ReferencePolicy | None,
    ) -> None:
        self.config = config
        self.topology = topology
        self._actor = actor
        self._reference = reference

    @classmethod
    def build(
        cls,
        config: RuntimeConfig,
        topology: Topology,
        *,
        metrics: Metrics | None = None,
    ) -> PolicyRuntime:
        owned = snapshot_config(config)
        validate_config(owned, topology)

        actor: ActorPolicy | None = None
        reference: ReferencePolicy | None = None
        hf_loader = HFModelLoader(topology)
        if owned.actor is not None:
            actor = ActorPolicy.build(
                owned.actor, topology, fused_lm_head_impl=owned.fused_lm_head_impl, metrics=metrics
            )
            hf_loader.load_into(
                actor.model,
                checkpoint_path=actor.config.model.local_path,
                parallel_dims=actor.parallel_dims,
            )
            actor.config.optimizations.init(
                actor.model,
                parallel_dims=actor.parallel_dims,
            )
        if owned.reference is not None:
            reference = ReferencePolicy.build(
                owned.reference, topology, fused_lm_head_impl=owned.fused_lm_head_impl
            )
            hf_loader.load_into(
                reference.model,
                checkpoint_path=reference.config.model.local_path,
                parallel_dims=reference.parallel_dims,
            )
            reference.config.optimizations.init(
                reference.model,
                parallel_dims=reference.parallel_dims,
            )
        return cls(
            config=owned,
            topology=topology,
            actor=actor,
            reference=reference,
        )

    @property
    def has_actor(self) -> bool:
        return self._actor is not None

    @property
    def actor(self) -> ActorPolicy:
        return self._require_actor()

    @property
    def reference(self) -> ReferencePolicy:
        return self._require_reference()

    @property
    def has_reference(self) -> bool:
        return self._reference is not None

    def load_actor(self) -> ActorPolicy:
        actor = self._require_actor()
        # Offloaded optimizer state stays on the host: update_actor() brackets it around
        # optimizer.step(), so neither forward/backward nor the rollout weight sync hold it.
        actor.load_model()
        return actor

    def load_reference(self) -> ReferencePolicy:
        reference = self._require_reference()
        reference.load()
        return reference

    def offload_actor(self) -> None:
        actor = self._actor
        if actor is None:
            return

        actor.offload_model()
        actor.offload_optimizer()

    def offload_reference(self) -> None:
        reference = self._reference
        if reference is None:
            return

        reference.offload()

    def compute_actor_log_probs(
        self,
        batch: PolicyBatch,
        *,
        temperature: float,
        calculate_entropy: bool = False,
        microbatch: MicrobatchConfig | None = None,
    ) -> PolicyOutput:
        return self._require_actor().compute_log_probs(
            batch,
            temperature=temperature,
            calculate_entropy=calculate_entropy,
            microbatch=microbatch,
        )

    def compute_reference_log_probs(
        self,
        batch: PolicyBatch,
        *,
        temperature: float,
        calculate_entropy: bool = False,
    ) -> PolicyOutput:
        return self._require_reference().compute_log_probs(
            batch,
            temperature=temperature,
            calculate_entropy=calculate_entropy,
        )

    def update_actor(
        self,
        request: ActorUpdateRequest,
        callback: ActorLossCallback,
    ) -> ActorUpdateResult:
        actor = self._require_actor()
        result = actor.update(request, callback)
        # Release optimizer state before rollout weight sync. The caller owns checkpoint waits.
        actor.offload_optimizer()
        return result

    def iter_actor_hf_weights(self, dtype: torch.dtype | None = None) -> Iterator[tuple[str, torch.Tensor]]:
        return self._require_actor().iter_hf_weights(dtype)

    def _require_actor(self) -> ActorPolicy:
        if self._actor is None:
            raise RuntimeError("PolicyRuntime has no actor role configured")
        return self._actor

    def _require_reference(self) -> ReferencePolicy:
        if self._reference is None:
            raise RuntimeError("PolicyRuntime has no reference role configured")
        return self._reference
