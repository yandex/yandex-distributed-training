from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch.distributed.checkpoint.stateful import Stateful

if TYPE_CHECKING:
    from ydt_rl.roles import ActorPolicy
    from ydt_rl.topology import Topology


@dataclass
class RankLocalRNGState(Stateful):
    topology: Topology

    def state_dict(self) -> dict[str, Any]:
        numpy_state = np.random.get_state(legacy=True)
        if not isinstance(numpy_state, tuple):
            raise TypeError("Expected the legacy NumPy RNG state tuple")
        algorithm, keys, position, has_gauss, cached = numpy_state
        state = {
            "cpu": torch.get_rng_state(),
            "python": random.getstate(),
            "numpy": {
                "algorithm": algorithm,
                "keys": torch.from_numpy(keys.astype(np.int64)),
                "position": position,
                "has_gauss": has_gauss,
                "cached": cached,
            },
        }
        if self.topology.device.type == "cuda":
            state["cuda"] = torch.cuda.get_rng_state(self.topology.device)
        return {f"rank-{self.topology.global_rank}": state}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        state = state_dict[f"rank-{self.topology.global_rank}"]
        torch.set_rng_state(state["cpu"])
        if self.topology.device.type == "cuda" and "cuda" in state:
            torch.cuda.set_rng_state(state["cuda"], self.topology.device)
        random.setstate(state["python"])
        numpy = state["numpy"]
        np.random.set_state(
            (
                numpy["algorithm"],
                numpy["keys"].numpy().astype(np.uint32),
                numpy["position"],
                numpy["has_gauss"],
                numpy["cached"],
            )
        )


@dataclass
class ActorCheckpointState:
    actor: ActorPolicy
    topology: Topology
    rng: RankLocalRNGState = field(init=False)

    def __post_init__(self) -> None:
        self.rng = RankLocalRNGState(self.topology)

    def dcp_state(self) -> dict[str, Stateful]:
        return {
            "actor": self.actor,
            "rng": self.rng,
        }


def actor_checkpoint_state(actor: ActorPolicy, topology: Topology) -> dict[str, Stateful]:
    return ActorCheckpointState(actor, topology).dcp_state()
