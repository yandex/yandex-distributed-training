from __future__ import annotations

from dataclasses import dataclass
from itertools import batched
from typing import TYPE_CHECKING, cast

import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.distributed._shard.sharded_tensor.api import ShardedTensor
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from torch.distributed.tensor.placement_types import _StridedShard
from ya_fsdp import RaggedShard, RaggedShardDTensor
from ydt_core.adapters import (
    ModuleWithCanonicalStateDictAdapter,
    ModuleWithHFStateDictAdapter,
    get_model_state_dict,
    get_named_parameters,
)
from ydt_core.checkpoint.embedding import hf_row_sharded_embedding_views

from ydt_rl.staging import hf_buffer_fqns, hf_export_dtype, materialization_dtype

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from ydt_core.adapters import ModelWithModuleFqnToIndexMapping

    from ydt_rl.topology import Topology


@dataclass(frozen=True)
class _Stage:
    tensors: dict[str, torch.Tensor]
    already_hf: bool = False


@dataclass(frozen=True)
class _LocalShard:
    key: str
    shape: torch.Size
    dtype: torch.dtype
    tensor: torch.Tensor | None


@dataclass(frozen=True)
class _ShardLayout:
    tile_offsets: tuple[int, ...]
    tile_shape: tuple[int, ...]
    offset_in_tile: int
    numel: int


@torch.no_grad()
def write_weight_shards(
    topology: Topology,
    model: ModelWithModuleFqnToIndexMapping,
    *,
    output_dir: Path,
    writer_count: int | None = None,
) -> tuple[dict[str, str], int]:
    """All ranks send shards. The first writer_count ranks assemble and write stages."""
    assert isinstance(model, torch.nn.Module)
    assert isinstance(model, ModuleWithHFStateDictAdapter)
    stages = _build_stages(model)
    parameter_names = frozenset(name for name, _ in get_named_parameters(model))
    buffer_keys = hf_buffer_fqns(model)
    weight_map: dict[str, str] = {}
    total_size = 0
    if writer_count is None:
        writer_count = topology.world_size
    for batch in batched(enumerate(stages, start=1), writer_count):
        state = _assemble_owned_stage(
            {rank: stage for rank, (_, stage) in enumerate(batch)},
            topology,
            parameter_names,
        )
        if topology.global_rank >= len(batch):
            continue
        file_index, stage = batch[topology.global_rank]
        if not stage.already_hf:
            if isinstance(model, ModuleWithCanonicalStateDictAdapter):
                state = model.convert_state_dict_to_canonical(state)
            state = model.convert_state_dict_to_hf(state)
        filename = f"model-{file_index:05d}-of-{len(stages):05d}.safetensors"
        cpu_stage = {
            name: tensor.detach()
            .to(dtype=hf_export_dtype(tensor, is_buffer=name in buffer_keys))
            .contiguous()
            .cpu()
            for name, tensor in state.items()
        }
        del state
        save_file(cpu_stage, output_dir / filename, metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(cpu_stage, filename))
        total_size += sum(tensor.nbytes for tensor in cpu_stage.values())
        del cpu_stage

    manifests: list[tuple[dict[str, str], int]] | None = (
        [({}, 0) for _ in range(topology.world_size)] if topology.global_rank == 0 else None
    )
    dist.gather_object((weight_map, total_size), manifests, dst=0)
    if manifests is None:
        return {}, 0
    return {key: path for mapping, _ in manifests for key, path in mapping.items()}, sum(
        size for _, size in manifests
    )


def _build_stages(model: ModelWithModuleFqnToIndexMapping) -> list[_Stage]:
    assert isinstance(model, torch.nn.Module)
    state = cast("dict[str, torch.Tensor]", get_model_state_dict(model))
    stages = []
    for _, names in sorted(model.index_to_fqns_mapping.items()):
        tensors = {name: state[name] for name in names if name in state}
        embeddings, views = hf_row_sharded_embedding_views(model, tensors)
        stages.append(_Stage({name: tensor for name, tensor in tensors.items() if name not in embeddings}))
        stages.extend(_Stage({key: view}, already_hf=True) for key, view in views.items())
    return stages


@torch.no_grad()
def _assemble_owned_stage(
    stages_by_rank: Mapping[int, _Stage], topology: Topology, parameter_names: frozenset[str]
) -> dict[str, torch.Tensor]:
    """Exchange one sharded tensor per active stage in each all-to-all."""
    rank = topology.global_rank
    result = {}
    local_shards: dict[int, list[_LocalShard]] = {}
    local_layouts: dict[int, list[_ShardLayout | None]] = {}
    for owner, stage in sorted(stages_by_rank.items()):
        local = []
        layouts = []
        for key, tensor in sorted(stage.tensors.items()):
            is_parameter = stage.already_hf or key in parameter_names
            dtype = materialization_dtype(tensor, torch.bfloat16 if is_parameter else None)
            if isinstance(tensor, (DTensor, RaggedShardDTensor, ShardedTensor)):
                shard, layout = _local_shard(tensor) or (None, None)
                local.append(_LocalShard(key, tensor.shape, dtype, shard))
                layouts.append(layout)
            elif owner == rank:
                result[key] = tensor.to(topology.device, dtype=dtype)
        if local:
            local_shards[owner] = local
            local_layouts[owner] = layouts

    if not local_shards:
        return result

    # YaFSDP shard_numels only describes the local group. Other mesh slices can have different splits.
    layouts_by_rank: list[dict[int, list[_ShardLayout | None]]] = [{} for _ in range(topology.world_size)]
    dist.all_gather_object(layouts_by_rank, local_layouts)

    for index in range(max(map(len, local_shards.values()))):
        active = {owner: parts[index] for owner, parts in local_shards.items() if index < len(parts)}
        shards = [source[rank][index] for source in layouts_by_rank] if rank in active else []
        full = _exchange_tensor_shards(active, shards, topology)
        if rank in active:
            assert full is not None
            result[active[rank].key] = full
    return result


def _local_shard(tensor: torch.Tensor) -> tuple[torch.Tensor, _ShardLayout] | None:
    if isinstance(tensor, ShardedTensor):
        # sharded_tensor_view creates at most one local shard per rank,
        # and slicing an HF embedding part cannot increase that count.
        shards = tensor.local_shards()
        if not shards:
            return None
        if len(shards) > 1:
            raise ValueError("HF all-to-all expects at most one local shard per rank")
        part = shards[0]
        return part.tensor, _ShardLayout(
            tuple(part.metadata.shard_offsets), tuple(part.metadata.shard_sizes), 0, part.tensor.numel()
        )

    assert isinstance(tensor, (DTensor, RaggedShardDTensor))
    mesh = tensor.device_mesh
    placements = tensor.placements
    offset_in_tile = 0
    if isinstance(tensor, RaggedShardDTensor):
        ragged = placements[0]
        assert isinstance(ragged, RaggedShard)
        offset_in_tile = ragged.global_offset
        placements = (Replicate(), *placements[1:])
    for axis, placement in enumerate(tensor.placements):
        if isinstance(placement, Replicate) and mesh.get_local_rank(axis) != 0:
            return None
        if not isinstance(placement, (Shard, _StridedShard, Replicate, RaggedShard)):
            raise ValueError(f"Unsupported HF export placement: {placement}")

    tile_shape, tile_offsets = compute_local_shape_and_global_offset(tensor.shape, mesh, placements)
    local = tensor.to_local()
    return local, _ShardLayout(tile_offsets, tile_shape, offset_in_tile, local.numel())


def _exchange_tensor_shards(
    parts_by_rank: Mapping[int, _LocalShard],
    shards: list[_ShardLayout | None],
    topology: Topology,
) -> torch.Tensor | None:
    empty = torch.empty(0, device=topology.device, dtype=torch.uint8)
    outgoing = [empty] * topology.world_size
    for dst, part in parts_by_rank.items():
        if part.tensor is not None:
            outgoing[dst] = _byte_view(part.tensor.to(topology.device, dtype=part.dtype).contiguous())

    incoming = [empty] * topology.world_size
    scratch_tiles: dict[tuple[int, ...], tuple[torch.Tensor, torch.Tensor]] = {}
    result = None
    owned = parts_by_rank.get(topology.global_rank)
    if owned is not None:
        result = torch.empty(owned.shape, dtype=owned.dtype, device=topology.device)
        for src, shard in enumerate(shards):
            if shard is None or shard.numel == 0:
                continue
            slices = tuple(
                slice(offset, offset + size)
                for offset, size in zip(shard.tile_offsets, shard.tile_shape, strict=True)
            )
            tile = result[slices]
            if not tile.is_contiguous():
                # All YaFSDP fragments of a strided tile receive into the same contiguous storage.
                if shard.tile_offsets not in scratch_tiles:
                    scratch_tiles[shard.tile_offsets] = tile, result.new_empty(shard.tile_shape)
                tile = scratch_tiles[shard.tile_offsets][1]
            fragment = tile.view(-1).narrow(0, shard.offset_in_tile, shard.numel)
            incoming[src] = _byte_view(fragment)
        if sum(buf.numel() for buf in incoming) != result.nbytes:
            raise ValueError("HF export shards do not cover the tensor")

    dist.all_to_all(incoming, outgoing)
    for target, tile in scratch_tiles.values():
        target.copy_(tile)
    return result


def _byte_view(tensor: torch.Tensor) -> torch.Tensor:
    # A trailing unit stride allows reinterpreting scalars and strided one-element shards too.
    return tensor.unsqueeze(-1).view(torch.uint8).view(-1)
