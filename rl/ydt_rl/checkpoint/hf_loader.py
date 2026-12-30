from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, cast, runtime_checkable

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.hf_storage import HuggingFaceStorageReader
from ydt_core.adapters import get_model_state_dict, set_model_state_dict
from ydt_core.checkpoint.canonical import from_canonical, to_canonical
from ydt_core.checkpoint.embedding import expand_hf_embedding_shards, hf_row_sharded_embedding_views

from ydt_rl.model.factory import load_ydt_compatible_hf_config

if TYPE_CHECKING:
    from pathlib import Path

    from ydt_core.distributed.parallel_dims import ParallelDims

    from ydt_rl.model.registry import PolicyModel
    from ydt_rl.topology import Topology


@runtime_checkable
class _HasHFWeightAliases(Protocol):
    hf_weight_aliases: ClassVar[dict[str, str]]


@dataclass(frozen=True)
class HFModelLoader:
    topology: Topology

    def load_into(
        self,
        destination: PolicyModel,
        *,
        checkpoint_path: str | Path,
        parallel_dims: ParallelDims | None = None,
    ) -> None:
        if self.topology.world_size > 1 and parallel_dims is None:
            raise ValueError("parallel_dims is required for distributed HF loading")
        mesh = parallel_dims.world_mesh if parallel_dims is not None else None
        storage_reader = HuggingFaceStorageReader(str(checkpoint_path))
        metadata = storage_reader.read_metadata().state_dict_metadata
        metadata_keys = metadata.keys()
        model_state = cast("dict[str, torch.Tensor]", get_model_state_dict(destination))
        # Row-sharded PLE tables load straight into each rank's rows; gathering them
        # through to/from_canonical would materialize the full table on every GPU.
        local_embeddings, hf_embedding_views = (
            hf_row_sharded_embedding_views(destination, model_state) if mesh is not None else ({}, {})
        )
        hf_state = to_canonical(
            model_state,
            model=destination,
            mesh=mesh,
            exclude_fqns=local_embeddings,
        )
        hf_state.update(expand_hf_embedding_shards(hf_embedding_views, metadata))
        checkpoint_embedding_fqn = next(
            (fqn for fqn in metadata_keys if fqn.endswith("embed_tokens.weight")),
            None,
        )
        checkpoint_output_fqn = next(
            (fqn for fqn in metadata_keys if fqn.endswith("lm_head.weight")),
            None,
        )
        _, source_has_tied_embeddings = load_ydt_compatible_hf_config(checkpoint_path)
        # FIXME: Preserve weight tying instead of materializing a separate output head
        # once ydt_core supports tied word embeddings.
        materialize_untied_output = (
            source_has_tied_embeddings
            and checkpoint_output_fqn is None
            and checkpoint_embedding_fqn is not None
            and "lm_head.weight" in hf_state
        )
        # Safetensors may store a tied parameter under just one of its names.
        # FIXME(YDTCORE-345): Move HF weight alias resolution to ydt-core.
        loaded_aliases = {}
        if isinstance(destination, _HasHFWeightAliases):
            for alias, key in destination.hf_weight_aliases.items():
                if key in hf_state and key not in metadata_keys and alias in metadata_keys:
                    hf_state[alias] = hf_state.pop(key)
                    loaded_aliases[alias] = key
        if materialize_untied_output:
            hf_state.pop("lm_head.weight")
        dcp.state_dict_loader.load(
            hf_state,
            storage_reader=storage_reader,
        )
        for alias, key in loaded_aliases.items():
            hf_state[key] = hf_state.pop(alias)
        if materialize_untied_output:
            assert checkpoint_embedding_fqn is not None
            hf_state["lm_head.weight"] = hf_state[checkpoint_embedding_fqn].clone()
        loaded_state = from_canonical(
            hf_state,
            model=destination,
            mesh=mesh,
            exclude_fqns=hf_embedding_views,
        )
        loaded_state.update(local_embeddings)
        set_model_state_dict(destination, cast("dict[str, Any]", loaded_state))


__all__ = ["HFModelLoader"]
