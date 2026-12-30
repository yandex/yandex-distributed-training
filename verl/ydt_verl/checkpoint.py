from __future__ import annotations

import json
import shutil
from typing import TYPE_CHECKING, Any

import torch
from transformers.utils import CHAT_TEMPLATE_DIR
from verl.trainer.config import CheckpointConfig
from ydt_rl import DcpCheckpointer, actor_checkpoint_state, export_hf, unstructure_config
from ydt_rl.checkpoint import CheckpointStorage
from ydt_rl.config import RuntimeConfig

if TYPE_CHECKING:
    from pathlib import Path

    from ydt_rl.roles import ActorPolicy


class EngineCheckpointer:
    def __init__(
        self,
        actor: ActorPolicy,
        config: CheckpointConfig | None = None,
        *,
        storage: CheckpointStorage = CheckpointStorage.SHARED,
    ) -> None:
        self.actor = actor
        self.storage = CheckpointStorage(storage)
        self.config = config if config is not None else CheckpointConfig()

        required = {"model", "optimizer", "extra"}
        if set(self.config.save_contents) not in (required, required | {"hf_model"}):
            raise ValueError("YDT checkpoints require model, optimizer and extra; hf_model is optional")
        if set(self.config.load_contents) not in (required, required | {"hf_model"}):
            raise ValueError("YDT resume requires model, optimizer and extra")
        if self.config.async_save or self.config.save_lora_only or not self.config.strict:
            raise NotImplementedError("YDT supports synchronous, strict, full-state checkpoints")

        state = actor_checkpoint_state(actor, actor.topology)
        self.store = DcpCheckpointer(state, actor.topology, storage=self.storage)
        self.saved_paths: list[Path] = []

    def close(self) -> None:
        self.store.close()

    def topology(self) -> dict[str, Any]:
        native = unstructure_config(RuntimeConfig(actor=self.actor.config))
        return {
            "world_size": self.actor.topology.world_size,
            "local_world_size": self.actor.topology.local_world_size,
            "parallelism": native["actor"].get("optimizations", {}).get("parallelism"),
        }

    def save(self, path: Path, step: int, keep: int | None) -> None:
        if keep is not None and keep < 0:
            raise ValueError("max_ckpt_to_keep must be non-negative")
        self.store.save(path)

        if "hf_model" in self.config.save_contents:
            self.export(path / "huggingface")
        if self.storage.is_directory_owner(self.actor.topology):
            metadata = {"format_version": 1, "global_step": step, "topology": self.topology()}
            temporary = path / "ydt.json.tmp"
            temporary.write_text(json.dumps(metadata, indent=2) + "\n")
            temporary.replace(path / "ydt.json")

        self.barrier()
        self.saved_paths.append(path)
        if keep:
            while len(self.saved_paths) > keep:
                previous = self.saved_paths.pop(0)
                if self.storage.is_directory_owner(self.actor.topology):
                    shutil.rmtree(previous)
            self.barrier()

    def load(self, path: Path, delete: bool) -> None:
        metadata = json.loads((path / "ydt.json").read_text())

        if metadata["format_version"] != 1 or metadata["topology"] != self.topology():
            raise ValueError("Checkpoint requires the same distributed topology and format")
        self.store.load(path)
        if delete:
            if self.storage.is_directory_owner(self.actor.topology):
                shutil.rmtree(path)
            self.barrier()

    def export(self, path: Path) -> None:
        if self.actor.topology.global_rank == 0 and path.exists():
            raise FileExistsError(f"HF export destination already exists: {path}")
        self.barrier()
        staging = path.with_name(f".{path.name}.incomplete")
        export_hf(staging, self.actor, storage=self.storage, use_all_to_all=True)

        if self.actor.topology.global_rank == 0:
            source = self.actor.config.model.local_path
            for directory in {CHAT_TEMPLATE_DIR, "chat_templates"}:
                if (source / directory).is_dir():
                    shutil.copytree(source / directory, staging / directory)

            for pattern in (
                "tokenizer*",
                "special_tokens_map.json",
                "chat_template*",
                "generation_config.json",
                "vocab.json",
                "merges.txt",
                "added_tokens.json",
                "processor_config.json",
                "preprocessor_config.json",
                "video_preprocessor_config.json",
            ):
                for file in source.glob(pattern):
                    if file.is_file():
                        shutil.copy2(file, staging / file.name)
        self.barrier()
        if self.actor.topology.global_rank == 0:
            staging.rename(path)
        self.barrier()

    def barrier(self) -> None:
        if self.actor.topology.world_size > 1:
            torch.distributed.barrier()
