import re
from collections.abc import Mapping

import torch
from torch.distributed._shard.sharded_tensor.api import ShardedTensor
from torch.distributed.checkpoint.metadata import STORAGE_TYPES, TensorStorageMetadata
from torch.distributed.tensor import DTensor, Replicate
from ya_fsdp import RaggedShardDTensor

from ydt_core.adapters import (
    ModuleWithCanonicalStateDictAdapter,
    ModuleWithHFStateDictAdapter,
    get_named_modules,
)
from ydt_core.distributed.vocab_parallel_embedding import VocabParallelEmbedding
from ydt_core.hf_format import HFFormat

from .offsets_mapping import (
    concatenate_row_sharded_views,
    sharded_tensor_view,
    slice_row_sharded_tensor,
)


def hf_row_sharded_embedding_views(
    model: torch.nn.Module,
    state_dict: Mapping[str, torch.Tensor],
    *,
    hf_format: HFFormat = HFFormat.DEFAULT,
    part_to_native_fqn: dict[str, str] | None = None,
    save_dtypes: Mapping[str, torch.dtype] | None = None,
) -> tuple[dict[str, DTensor | RaggedShardDTensor], dict[str, ShardedTensor]]:
    """Expose HF views of local shards and optionally record their native weight names."""
    assert isinstance(model, ModuleWithHFStateDictAdapter)
    native_weights: dict[str, DTensor | RaggedShardDTensor] = {}
    hf_views: dict[str, ShardedTensor] = {}
    for name, module in get_named_modules(model):
        if not isinstance(module, VocabParallelEmbedding):
            continue
        native_key = f"{name}.weight" if name else "weight"
        weight = state_dict.get(native_key)
        if not isinstance(weight, (DTensor, RaggedShardDTensor)) or all(
            isinstance(placement, Replicate) for placement in weight.placements
        ):
            continue
        source = torch.empty(weight.shape, dtype=weight.dtype, device="meta")
        native_state = {native_key: source}
        canonical_state: dict[str, torch.Tensor]
        if isinstance(model, ModuleWithCanonicalStateDictAdapter):
            canonical_state = model.convert_state_dict_to_canonical(native_state)
        else:
            canonical_state = native_state
        hf_state: dict[str, torch.Tensor] = model.convert_state_dict_to_hf(
            canonical_state, hf_format=hf_format
        )
        ranges: list[tuple[int, int, str]] = []
        for key, tensor in hf_state.items():
            storage_offset = int(tensor.storage_offset())
            if (
                tensor.shape[1:] != source.shape[1:]
                or tensor.stride() != source.stride()
                or tensor.untyped_storage() is not source.untyped_storage()
                or storage_offset % source.stride(0)
            ):
                raise ValueError(
                    f"HF embedding adapter must preserve row views: {native_key}"
                )
            start = storage_offset // source.stride(0)
            ranges.append((start, tensor.shape[0], key))
        end = 0
        for start, rows, _ in sorted(ranges):
            if start != end or rows <= 0:
                raise ValueError(
                    f"HF embedding views must partition the table: {native_key}"
                )
            end += rows
        if end != source.shape[0]:
            raise ValueError(f"HF embedding views must cover the table: {native_key}")
        table = sharded_tensor_view(
            weight, dtype=save_dtypes[native_key] if save_dtypes is not None else None
        )
        for start, rows, key in ranges:
            hf_views[key] = slice_row_sharded_tensor(
                table, row_start=start, num_rows=rows
            )
            if part_to_native_fqn is not None:
                part_to_native_fqn[key] = native_key
        native_weights[native_key] = weight
    return native_weights, hf_views


def expand_hf_embedding_shards[StateValue](  # noqa: PLR0912
    state_dict: Mapping[str, StateValue], metadata: Mapping[str, STORAGE_TYPES]
) -> dict[str, StateValue | ShardedTensor]:
    """Map numbered HF parts to row views using checkpoint, not runtime, shard count."""
    result: dict[str, StateValue | ShardedTensor] = dict(state_dict)
    groups: dict[str, list[tuple[int, str, ShardedTensor]]] = {}
    for key, table in state_dict.items():
        if not isinstance(table, ShardedTensor) or not key.endswith("weight"):
            continue
        match = re.fullmatch(r"(.*)shard_(\d+)\.weight", key)
        base = f"{match[1]}weight" if match else key
        groups.setdefault(base, []).append((int(match[2]) if match else 0, key, table))
    for key, destinations in groups.items():
        pattern = re.compile(
            rf"{re.escape(key.removesuffix('weight'))}shard_(\d+)\.weight"
        )
        parts = sorted(
            (int(match[1]), fqn)
            for fqn in metadata
            if (match := pattern.fullmatch(fqn)) is not None
        )
        if parts and key in metadata:
            raise ValueError(f"Ambiguous HF embedding shards for {key}")
        # Preserve ordinary strict/partial loading when the saved layout matches.
        if all(
            fqn not in metadata
            or (
                isinstance(saved := metadata[fqn], TensorStorageMetadata)
                and saved.size == table.metadata().size
            )
            for _, fqn, table in destinations
        ) and any(fqn in metadata for _, fqn, _ in destinations):
            continue
        if not parts and key not in metadata:
            continue
        parts = parts or [(0, key)]
        if [index for index, _ in parts] != list(range(len(parts))):
            raise ValueError(f"Non-contiguous HF embedding shards for {key}")
        destinations.sort()
        if [index for index, _, _ in destinations] != list(range(len(destinations))):
            raise ValueError(f"Non-contiguous runtime embedding shards for {key}")
        combined = concatenate_row_sharded_views([view for _, _, view in destinations])
        shape = combined.metadata().size
        start = 0
        for _, fqn in parts:
            saved = metadata[fqn]
            if (
                not isinstance(saved, TensorStorageMetadata)
                or saved.size[1:] != shape[1:]
            ):
                raise ValueError(f"Unexpected HF embedding shard shape for {fqn}")
            start += saved.size[0]
        if start != shape[0]:
            raise ValueError(f"HF embedding shards do not cover the table: {key}")
        for _, fqn, _ in destinations:
            del result[fqn]
        start = 0
        for _, fqn in parts:
            saved = metadata[fqn]
            assert isinstance(saved, TensorStorageMetadata)
            result[fqn] = slice_row_sharded_tensor(
                combined, row_start=start, num_rows=saved.size[0]
            )
            start += saved.size[0]
    return result
