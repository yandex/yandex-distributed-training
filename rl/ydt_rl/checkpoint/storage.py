from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ydt_rl.topology import Topology


class CheckpointStorage(StrEnum):
    """Filesystem visibility of checkpoint directories across nodes.

    SHARED: all nodes see the same directory. Global rank 0 manages it.
    NODE_LOCAL: each node has its own directory at the same path.
    Local rank 0 on each node manages that node's directory.

    DCP and HF export select shard writers independently of directory ownership.
    """

    SHARED = "shared"
    NODE_LOCAL = "node_local"

    def is_directory_owner(self, topology: Topology) -> bool:
        if self is CheckpointStorage.SHARED:
            return topology.global_rank == 0
        return topology.local_rank == 0
