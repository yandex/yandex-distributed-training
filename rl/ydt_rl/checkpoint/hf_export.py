from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch
from safetensors.torch import save_file
from ydt_core.adapters import (
    ModelWithHFStateDictAdapter,
    ModelWithModuleFqnToIndexMapping,
    get_model_state_dict,
)
from ydt_core.checkpoint.canonical import materialize_state_dict
from ydt_core.checkpoint.embedding import hf_row_sharded_embedding_views

from ydt_rl.checkpoint import hf_export_all_to_all
from ydt_rl.checkpoint.storage import CheckpointStorage
from ydt_rl.staging import hf_buffer_fqns, hf_export_dtype, iter_hf_state_dict_by_stage

if TYPE_CHECKING:
    from ydt_rl.roles.actor import ActorPolicy
    from ydt_rl.topology import Topology


logger = logging.getLogger(__name__)


def export_hf(
    output_dir: Path,
    actor: ActorPolicy,
    *,
    storage: CheckpointStorage = CheckpointStorage.NODE_LOCAL,
    single_writer_rank: int | None = None,
    use_all_to_all: bool = False,
) -> None:
    """Export the model in Hugging Face format.

    All ranks must use the same single_writer_rank and use_all_to_all.
    By default, ranks split the weight-shard writes and global rank 0 writes
    the model config and weight index. All writes finish before any rank returns.
    The caller is responsible for publishing the export.

    If single_writer_rank is set, that rank writes all files with the same shard layout.
    On node-local storage, the complete export resides on that rank's host.

    With multiple ranks and no single_writer_rank, use_all_to_all=True enables the experimental
    exporter. Each stage owner assembles and writes its stage before the next batch.
    With node-local storage only ranks on the first node write, so the complete
    export is available on the host of global rank 0.
    """
    topology = actor.topology
    if single_writer_rank is None:
        owns_directory = topology.global_rank == 0 if use_all_to_all else storage.is_directory_owner(topology)
        metadata_rank = 0
    else:
        if not 0 <= single_writer_rank < topology.world_size:
            raise ValueError("single_writer_rank must be within world_size")
        owns_directory = topology.global_rank == single_writer_rank
        metadata_rank = single_writer_rank
        if use_all_to_all and owns_directory:
            logger.warning(
                "single_writer_rank=%d overrides use_all_to_all=True. Using standard HF export.",
                single_writer_rank,
            )

    model = cast("ModelWithModuleFqnToIndexMapping", actor.model)
    output_dir = Path(output_dir)
    if owns_directory:
        if output_dir.exists():
            raise FileExistsError(f"HF export destination already exists: {output_dir}")
        output_dir.mkdir(parents=True)
    _barrier(topology)

    assert isinstance(model, ModelWithHFStateDictAdapter)
    source_config = _source_config(actor.config.model.local_path)
    # Special-token IDs belong to the source HF contract, not the YDT architecture.
    config = model.build_hf_config_dict(
        dtype="bfloat16",
        bos_token_id=_token_id(source_config, "bos_token_id"),
        eos_token_id=_token_id(source_config, "eos_token_id"),
    )
    for name in ("vision_start_token_id", "vision_end_token_id", "image_token_id", "video_token_id"):
        if name in config and name in source_config:
            config[name] = source_config[name]
    expected_keys = set(model.hf_fqn_to_index_mapping())
    if use_all_to_all and topology.world_size > 1 and single_writer_rank is None:
        writer_count = (
            topology.local_world_size if storage is CheckpointStorage.NODE_LOCAL else topology.world_size
        )
        weight_map, total_size = hf_export_all_to_all.write_weight_shards(
            topology, model, output_dir=output_dir, writer_count=writer_count
        )
    else:
        weight_map, total_size = _write_owned_shards(
            topology,
            model,
            output_dir=output_dir,
            group_count=len(model.index_to_fqns_mapping),
            single_writer_rank=single_writer_rank,
        )
    _barrier(topology)
    if topology.global_rank == metadata_rank:
        _write_metadata(
            output_dir=output_dir,
            config=config,
            expected_keys=expected_keys,
            weight_map=weight_map,
            total_size=total_size,
        )
    _barrier(topology)


def _barrier(topology: Topology) -> None:
    if topology.world_size > 1:
        torch.distributed.barrier()


def _write_owned_shards(
    topology: Topology,
    model: ModelWithModuleFqnToIndexMapping,
    *,
    output_dir: Path,
    group_count: int,
    single_writer_rank: int | None,
) -> tuple[dict[str, str], int]:
    assert isinstance(model, torch.nn.Module)
    weight_map: dict[str, str] = {}
    total_size = 0
    # Owners write after the last collective: a copy to host during the gather stalls every rank.
    # FIXME: Bound this GPU buffer without stalling collectives; single_writer_rank
    # currently retains a full model in export dtype on one rank.
    owned: list[tuple[dict[str, torch.Tensor], Path]] = []
    # One file per stage, plus one per HF part of each row-sharded table.
    _, hf_views = hf_row_sharded_embedding_views(
        model, cast("dict[str, torch.Tensor]", get_model_state_dict(model))
    )
    file_count = group_count + len(hf_views)
    buffer_keys = hf_buffer_fqns(model)
    for shard_index, (_stage_index, stage) in enumerate(
        iter_hf_state_dict_by_stage(
            model, device=topology.device, include_buffers=True, dtype=torch.bfloat16
        ),
        start=1,
    ):
        filename = f"model-{shard_index:05d}-of-{file_count:05d}.safetensors"
        weight_map.update(dict.fromkeys(stage, filename))
        total_size += sum(
            tensor.numel() * hf_export_dtype(tensor, is_buffer=name in buffer_keys).itemsize
            for name, tensor in stage.items()
        )
        owner = (shard_index - 1) % topology.world_size if single_writer_rank is None else single_writer_rank
        if topology.global_rank == owner:
            device_stage = {
                name: tensor.detach()
                .to(dtype=hf_export_dtype(tensor, is_buffer=name in buffer_keys))
                .contiguous()
                for name, tensor in stage.items()
            }
            owned.append((device_stage, output_dir / filename))
        del stage
    while owned:
        device_stage, path = owned.pop(0)
        cpu_stage = {name: tensor.to("cpu") for name, tensor in device_stage.items()}
        del device_stage
        cpu_stage = materialize_state_dict(cpu_stage, consume=True)
        save_file(cpu_stage, path, metadata={"format": "pt"})
    return weight_map, total_size


def _write_metadata(
    *,
    output_dir: Path,
    config: dict[str, object],
    expected_keys: set[str],
    weight_map: dict[str, str],
    total_size: int,
) -> None:
    if set(weight_map) != expected_keys:
        raise ValueError(
            "HF export key mismatch: "
            f"missing={sorted(expected_keys - set(weight_map))[:5]}, "
            f"unexpected={sorted(set(weight_map) - expected_keys)[:5]}"
        )
    with (output_dir / "model.safetensors.index.json").open("w") as stream:
        json.dump(
            {"metadata": {"total_size": total_size}, "weight_map": weight_map},
            stream,
            indent=2,
            sort_keys=True,
        )
        stream.write("\n")
    with (output_dir / "config.json").open("w") as stream:
        json.dump(config, stream, indent=2, sort_keys=True)
        stream.write("\n")


def _source_config(source_hf_path: Path) -> dict[str, object]:
    with (source_hf_path / "config.json").open() as stream:
        return cast("dict[str, object]", json.load(stream))


def _token_id(config: dict[str, object], name: str) -> int | None:
    value = config.get(name)
    if not isinstance(value, int) and isinstance(text_config := config.get("text_config"), dict):
        value = text_config.get(name)
    return value if isinstance(value, int) else None


__all__ = ["export_hf"]
