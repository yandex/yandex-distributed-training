from collections.abc import Sequence

import torch
import torch.distributed as dist
from torch.distributed._shard.metadata import ShardMetadata
from torch.distributed._shard.sharded_tensor import init_from_local_shards
from torch.distributed._shard.sharded_tensor.api import ShardedTensor
from torch.distributed._shard.sharded_tensor.metadata import ShardedTensorMetadata
from torch.distributed._shard.sharded_tensor.shard import Shard as LocalShard
from torch.distributed.tensor import DTensor, Replicate, Shard
from ya_fsdp import RaggedShard, RaggedShardDTensor


@torch.no_grad()
def sharded_tensor_view(
    weight: DTensor | RaggedShardDTensor, *, dtype: torch.dtype | None = None
) -> ShardedTensor:
    """Expose Shard/Replicate layouts as DCP views of local storage.

    At least one Shard placement is required. Multiple sharding axes require
    named mesh dimensions. A YaFSDP RaggedShard is supported on a singleton axis.
    """
    mesh = weight.device_mesh
    coordinate = mesh.get_coordinate()
    if coordinate is None:
        raise ValueError("Current rank does not belong to the tensor mesh")
    local_shape: list[int] = list(weight.shape)
    offsets: list[int] = [0] * weight.ndim
    shard_dims: list[int] = []
    for mesh_dim, placement in enumerate(weight.placements):
        if type(placement) is Shard:
            shard_dims.append(mesh_dim)
            size, offset = placement.local_shard_size_and_offset(
                local_shape[placement.dim], mesh.size(mesh_dim), coordinate[mesh_dim]
            )
            local_shape[placement.dim] = size
            offsets[placement.dim] += offset
        elif not (
            isinstance(placement, Replicate)
            or (isinstance(placement, RaggedShard) and mesh.size(mesh_dim) == 1)
        ):
            raise ValueError(
                "Expected Shard, Replicate, or singleton RaggedShard placements"
            )
    if len(shard_dims) == 1:
        group = mesh.get_group(shard_dims[0])
    else:
        if mesh.mesh_dim_names is None:
            raise ValueError("Hierarchical shard views require named mesh dimensions")
        group = (
            mesh[tuple(mesh.mesh_dim_names[dim] for dim in shard_dims)]
            ._flatten()
            .get_group()
        )
    local_weight = weight.to_local().detach().view(local_shape).to(dtype=dtype)
    local_shards: list[LocalShard] = []
    if local_weight.numel():
        local_shards.append(
            LocalShard(
                local_weight,
                ShardMetadata(
                    shard_offsets=offsets,
                    shard_sizes=local_shape,
                    placement=f"rank:{dist.get_rank()}/{local_weight.device}",
                ),
            )
        )
    return init_from_local_shards(
        local_shards,
        weight.shape,
        process_group=group,
    )


def slice_row_sharded_tensor(
    table: ShardedTensor, *, row_start: int, num_rows: int
) -> ShardedTensor:
    """Rebase row offsets while retaining views of the original local storage."""
    table_metadata = table.metadata()
    local_by_offset: dict[tuple[int, ...], torch.Tensor] = {
        tuple(shard.metadata.shard_offsets): shard.tensor
        for shard in table.local_shards()
    }
    metadata: list[ShardMetadata] = []
    local_shards: list[LocalShard] = []
    for owner in table_metadata.shards_metadata:
        owner_start = owner.shard_offsets[0]
        start = max(owner_start, row_start)
        end = min(owner_start + owner.shard_sizes[0], row_start + num_rows)
        if start >= end:
            continue
        shard = ShardMetadata(
            shard_offsets=[start - row_start, *owner.shard_offsets[1:]],
            shard_sizes=[end - start, *owner.shard_sizes[1:]],
            placement=owner.placement,
        )
        metadata.append(shard)
        owner_offset = tuple(owner.shard_offsets)
        if owner_offset in local_by_offset:
            local_shards.append(
                LocalShard(
                    local_by_offset[owner_offset].narrow(
                        0, start - owner_start, end - start
                    ),
                    shard,
                )
            )
    return ShardedTensor._init_from_local_shards_and_global_metadata(
        local_shards,
        ShardedTensorMetadata(
            shards_metadata=metadata,
            size=torch.Size((num_rows, *table_metadata.size[1:])),
            tensor_properties=table_metadata.tensor_properties,
        ),
        process_group=table._process_group,
    )


def concatenate_row_sharded_views(tables: Sequence[ShardedTensor]) -> ShardedTensor:
    """Join row metadata and local views without assembling the embedding weights."""
    first = tables[0].metadata()
    metadata: list[ShardMetadata] = []
    local_shards: list[LocalShard] = []
    offset = 0
    for table in tables:
        current = table.metadata()
        if (
            current.size[1:] != first.size[1:]
            or current.tensor_properties != first.tensor_properties
        ):
            raise ValueError("Incompatible HF embedding shard metadata")
        local = {
            tuple(shard.metadata.shard_offsets): shard.tensor
            for shard in table.local_shards()
        }
        for owner in current.shards_metadata:
            shard = ShardMetadata(
                shard_offsets=[
                    offset + owner.shard_offsets[0],
                    *owner.shard_offsets[1:],
                ],
                shard_sizes=owner.shard_sizes,
                placement=owner.placement,
            )
            metadata.append(shard)
            if tuple(owner.shard_offsets) in local:
                local_shards.append(
                    LocalShard(local[tuple(owner.shard_offsets)], shard)
                )
        offset += current.size[0]
    return ShardedTensor._init_from_local_shards_and_global_metadata(
        local_shards,
        ShardedTensorMetadata(
            shards_metadata=metadata,
            size=torch.Size((offset, *first.size[1:])),
            tensor_properties=first.tensor_properties,
        ),
        process_group=tables[0]._process_group,
    )
