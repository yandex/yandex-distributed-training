from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch.distributed
from torch.distributed.checkpoint.default_planner import DefaultSavePlanner
from torch.distributed.checkpoint.state_dict_loader import load
from torch.distributed.checkpoint.state_dict_saver import save
from ydt_core.checkpoint.manager import DefaultLoadPlanner

from ydt_rl.checkpoint.storage import CheckpointStorage

if TYPE_CHECKING:
    from pathlib import Path

    from torch.distributed.checkpoint.stateful import Stateful

    from ydt_rl.topology import Topology


@dataclass
class DcpCheckpointer:
    """DCP saves and loads of ``state``; background saves share one writer thread and gloo group."""

    state: dict[str, Stateful]
    topology: Topology
    storage: CheckpointStorage = CheckpointStorage.NODE_LOCAL
    _writer: ThreadPoolExecutor | None = field(default=None, init=False, repr=False)
    _writer_group: torch.distributed.ProcessGroup | None = field(default=None, init=False, repr=False)
    _pending_save: Future[None] | None = field(default=None, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)

    @property
    def save_done(self) -> bool:
        pending = self._pending_save
        if pending is None:
            return True
        if not pending.done():
            return False
        pending.result()
        return True

    def wait(self) -> None:
        if self._pending_save is not None:
            self._pending_save.result()
            self._pending_save = None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.wait()
        finally:
            if self._writer is not None:
                self._writer.shutdown(wait=True)
                self._writer = None
            self._pending_save = None

    def save(self, path: Path) -> Path:
        self.wait()
        self._create_directory(path)
        save(
            self.state,
            checkpoint_id=path,
            planner=DefaultSavePlanner(enable_plan_caching=True),
            use_collectives=False,
        )
        self._barrier()
        return path

    def save_async(self, path: Path) -> Future[None]:
        """Start a rank-local save and return without waiting for the write.

        The state dict is taken here, on the caller thread; the writer only serializes it, so the
        caller must call ``wait()`` before reusing those buffers. Closing waits for the write
        and shuts down its executor; process groups remain owned by the launcher.
        """
        self.wait()
        self._create_directory(path)
        state_dict = {key: value.state_dict() for key, value in self.state.items()}
        writer, group = self._background_writer()
        self._pending_save = writer.submit(
            save,
            state_dict,
            checkpoint_id=path,
            planner=DefaultSavePlanner(enable_plan_caching=True),
            process_group=group,
            use_collectives=False,
        )
        return self._pending_save

    def load(self, path: Path) -> Path:
        if self._closed:
            raise RuntimeError("Checkpointer is closed")
        self.wait()
        if not path.is_dir():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        load(
            self.state,
            checkpoint_id=path,
            planner=DefaultLoadPlanner(allow_partial_load=False),
        )
        self._barrier()
        return path

    def _background_writer(self) -> tuple[ThreadPoolExecutor, torch.distributed.ProcessGroup | None]:
        """The writer's own gloo group keeps its collectives off the NCCL group of the caller thread."""
        if self._writer is None:
            self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ydt-dcp-save")
            if self.topology.world_size > 1:
                self._writer_group = torch.distributed.new_group(backend="gloo")
        return self._writer, self._writer_group

    def _create_directory(self, path: Path) -> None:
        if self._closed:
            raise RuntimeError("Checkpointer is closed")
        # The directory itself may exist already: an HF export can be written into it first.
        if self.storage.is_directory_owner(self.topology):
            if any(path.glob("*.metadata")):
                raise FileExistsError(f"checkpoint already exists: {path}")
            path.mkdir(parents=True, exist_ok=True)
        self._barrier()

    def _barrier(self) -> None:
        if self.topology.world_size > 1:
            torch.distributed.barrier()


__all__ = ["DcpCheckpointer"]
