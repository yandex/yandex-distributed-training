from collections.abc import Collection, Mapping, Sequence
from typing import cast

import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from torch.distributed.tensor.placement_types import Placement, Replicate, Shard
from ya_fsdp import RaggedShard, RaggedShardDTensor

from ydt_core.adapters import (
    ModelWithCanonicalStateDictAdapter,
    ModelWithHFStateDictAdapter,
    ModelWithModuleFqnToIndexMapping,
    ModuleWithCanonicalStateDictAdapter,
    ModuleWithHFStateDictAdapter,
    get_model_state_dict,
)
from ydt_core.device import device_type
from ydt_core.hf_format import HFFormat


def from_canonical(
    state_dict: dict[str, torch.Tensor],
    *,
    model: ModelWithModuleFqnToIndexMapping,
    mesh: DeviceMesh | None = None,
    hf: bool = True,
    hf_format: HFFormat = HFFormat.DEFAULT,
    on_cpu: bool = False,
    exclude_fqns: Collection[str] = (),
    consume: bool = False,
) -> dict[str, torch.Tensor]:
    """Restore runtime weights from HF or canonical weights.

    With a mesh, shard the converted weights like the model parameters.
    With consume=True, pop each input as it is read, leaving excluded keys intact.
    """
    model_state_dict = get_model_state_dict(model) if mesh is not None else {}
    new_state_dict = {}
    if hf:
        assert isinstance(model, ModelWithHFStateDictAdapter)
        index_to_fqns_mapping = model.hf_index_to_fqns_mapping(hf_format=hf_format)
    elif isinstance(model, ModelWithCanonicalStateDictAdapter):
        index_to_fqns_mapping = model.canonical_index_to_fqns_mapping
    else:
        index_to_fqns_mapping = model.index_to_fqns_mapping
    get_tensor = state_dict.pop if consume else state_dict.__getitem__
    for fqns in index_to_fqns_mapping.values():
        index_state_dict = {
            fqn: _prepare_tensor(get_tensor(fqn), mesh=mesh, on_cpu=on_cpu)
            for fqn in fqns
            if fqn not in exclude_fqns
        }
        if hf and isinstance(model, ModuleWithHFStateDictAdapter):
            index_state_dict = model.convert_state_dict_from_hf(
                index_state_dict, hf_format=hf_format
            )
        if isinstance(model, ModuleWithCanonicalStateDictAdapter):
            index_state_dict = model.convert_state_dict_from_canonical(index_state_dict)
        index_state_dict = materialize_state_dict(index_state_dict, consume=True)
        if mesh is not None:
            for fqn in index_state_dict:
                like = model_state_dict[fqn]
                if isinstance(like, (DTensor, RaggedShardDTensor)):
                    index_state_dict[fqn] = distribute_tensor_like(
                        index_state_dict[fqn], like
                    )
        new_state_dict.update(index_state_dict)
    return new_state_dict


def to_canonical(
    state_dict: dict[str, torch.Tensor],
    *,
    model: ModelWithModuleFqnToIndexMapping,
    mesh: DeviceMesh | None = None,
    hf: bool = True,
    hf_format: HFFormat = HFFormat.DEFAULT,
    on_cpu: bool = False,
    exclude_fqns: Collection[str] = (),
    save_dtypes: Mapping[str, torch.dtype] | None = None,
) -> dict[str, torch.Tensor]:
    """Convert runtime weights to HF by default or to canonical with hf=False.

    With a mesh, shard the converted weights along the axes declared by the model.
    """
    new_state_dict = {}
    if hf:
        assert isinstance(model, ModuleWithHFStateDictAdapter)
        fqn_to_shard_dim_mapping = model.hf_fqn_to_shard_dim_mapping(
            hf_format=hf_format
        )
    elif isinstance(model, ModuleWithCanonicalStateDictAdapter):
        fqn_to_shard_dim_mapping = model.canonical_fqn_to_shard_dim_mapping
    else:
        fqn_to_shard_dim_mapping = dict.fromkeys(state_dict, 0)
    for fqns in model.index_to_fqns_mapping.values():
        index_state_dict = {}
        for fqn in fqns:
            if fqn in exclude_fqns:
                continue
            tensor = state_dict[fqn]
            if save_dtypes is not None:
                tensor = tensor.to(save_dtypes[fqn])
            index_state_dict[fqn] = _prepare_tensor(tensor, mesh=mesh, on_cpu=on_cpu)
        if isinstance(model, ModuleWithCanonicalStateDictAdapter):
            index_state_dict = model.convert_state_dict_to_canonical(index_state_dict)
        if hf and isinstance(model, ModuleWithHFStateDictAdapter):
            index_state_dict = model.convert_state_dict_to_hf(
                index_state_dict, hf_format=hf_format
            )
        index_state_dict = materialize_state_dict(index_state_dict, consume=True)
        if mesh is not None:
            for fqn in index_state_dict:
                if fqn in fqn_to_shard_dim_mapping:
                    index_state_dict[fqn] = distribute_tensor(
                        index_state_dict[fqn],
                        mesh,
                        (Shard(fqn_to_shard_dim_mapping[fqn]),),
                    )
        new_state_dict.update(index_state_dict)
    return new_state_dict


def materialize_state_dict(
    state: dict[str, torch.Tensor], *, consume: bool = False
) -> dict[str, torch.Tensor]:
    """Make tensors contiguous and give every alias its own compact storage."""
    # Check before making views contiguous so even the first slice releases its backing storage.
    by_storage: dict[tuple[torch.device, int], list[str]] = {}
    for name, tensor in state.items():
        if not tensor.is_meta:
            ptr = tensor.untyped_storage().data_ptr()
            if ptr:
                by_storage.setdefault((tensor.device, ptr), []).append(name)
    shared = {key for keys in by_storage.values() if len(keys) > 1 for key in keys}

    result = {}
    get_tensor = state.pop if consume else state.__getitem__
    names = tuple(state) if consume else state.keys()
    for name in names:
        tensor = get_tensor(name)
        result[name] = (
            tensor.clone(memory_format=torch.contiguous_format)
            if name in shared
            else tensor.contiguous()
        )
    return result


def distribute_tensor_like(
    tensor: torch.Tensor, like: DTensor | RaggedShardDTensor
) -> torch.Tensor | DTensor | RaggedShardDTensor:
    if isinstance(like, DTensor):
        return distribute_tensor(tensor, like.device_mesh, like.placements)
    elif isinstance(like, RaggedShardDTensor):
        return yafsdp_distribute_tensor(tensor, like.device_mesh, like.placements)


def distribute_tensor(
    tensor: torch.Tensor,
    device_mesh: DeviceMesh,
    placements: Sequence[Placement],
) -> DTensor:
    local_shape, global_offsets = compute_local_shape_and_global_offset(
        tensor.shape, device_mesh, placements
    )
    local_tensor = tensor[
        *(
            slice(global_offset, global_offset + local_numel)
            for global_offset, local_numel in zip(
                global_offsets, local_shape, strict=True
            )
        )
    ].clone()
    spec = DTensorSpec(
        device_mesh,
        tuple(placements),
        tensor_meta=TensorMeta(tensor.shape, tensor.stride(), tensor.dtype),
    )
    return DTensor(local_tensor, spec, requires_grad=tensor.requires_grad)  # type: ignore[no-untyped-call]


def yafsdp_distribute_tensor(
    tensor: torch.Tensor,
    device_mesh: DeviceMesh,
    placements: Sequence[Placement],
) -> RaggedShardDTensor:
    if not placements or not isinstance(placements[0], RaggedShard):
        raise ValueError(f"First placement must be a RaggedShard, got {placements}.")
    ragged_shard = cast("RaggedShard", placements[0])
    if len(placements) > 1:
        local_shape, global_offsets = compute_local_shape_and_global_offset(
            tensor.shape, device_mesh, (Replicate(), *placements[1:])
        )
        local_tensor = tensor[
            *(
                slice(global_offset, global_offset + local_numel)
                for global_offset, local_numel in zip(
                    global_offsets, local_shape, strict=True
                )
            )
        ]
    else:
        local_tensor = tensor
    local_tensor = local_tensor.reshape(-1)[
        ragged_shard.global_offset : ragged_shard.global_offset
        + ragged_shard.local_numel
    ].clone()
    spec = DTensorSpec(
        device_mesh,
        tuple(placements),
        tensor_meta=TensorMeta(tensor.shape, tensor.stride(), tensor.dtype),
    )
    return RaggedShardDTensor(local_tensor, spec, requires_grad=tensor.requires_grad)


def _prepare_tensor(
    tensor: torch.Tensor,
    *,
    mesh: DeviceMesh | None,
    on_cpu: bool,
) -> torch.Tensor:
    if tensor.is_meta:
        if mesh is not None and isinstance(tensor, (DTensor, RaggedShardDTensor)):
            return torch.empty_strided(
                tensor.shape,
                tensor.stride(),
                dtype=tensor.dtype,
                device="meta",
                requires_grad=tensor.requires_grad,
            )
        return tensor

    if mesh is not None:
        if isinstance(tensor, (DTensor, RaggedShardDTensor)):
            tensor = cast(
                "DTensor | RaggedShardDTensor", tensor.to(device_type)
            ).full_tensor()
        return tensor.to("cpu" if on_cpu else device_type)

    return tensor.cpu() if on_cpu else tensor
