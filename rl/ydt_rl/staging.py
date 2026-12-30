"""One-stage-at-a-time parameter materialization and HF conversion."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from torch.distributed.tensor import DTensor
from ya_fsdp import RaggedShardDTensor
from ydt_core.adapters import (
    ModelWithModuleFqnToIndexMapping,
    ModuleWithCanonicalStateDictAdapter,
    ModuleWithHFStateDictAdapter,
    get_model_state_dict,
    get_named_buffers,
    get_named_parameters,
)
from ydt_core.checkpoint.embedding import hf_row_sharded_embedding_views

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator

    from torch.distributed._shard.sharded_tensor.api import ShardedTensor


def materialization_dtype(tensor: torch.Tensor, dtype: torch.dtype | None) -> torch.dtype:
    # Use the global shape: YaFSDP can flatten a matrix into a one-dimensional local shard.
    if dtype is not None and tensor.dtype.is_floating_point and len(tensor.shape) >= 2:
        return dtype
    return tensor.dtype


@torch.no_grad()
def _gather_sharded_tensor(
    table: ShardedTensor,
    *,
    device: torch.device | str,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Materialize a sharded view without gathering its parent table; ``dtype`` casts its rows."""
    metadata = table.metadata()
    output = torch.zeros(
        metadata.size,
        dtype=materialization_dtype(table, dtype),
        device=device,
    )
    for shard in table.local_shards():
        indices = tuple(
            slice(offset, offset + size)
            for offset, size in zip(
                shard.metadata.shard_offsets,
                shard.metadata.shard_sizes,
                strict=True,
            )
        )
        output[indices].copy_(shard.tensor)
    torch.distributed.all_reduce(output, group=table._process_group)
    return output


def _materialize_parameter(
    param: torch.nn.Parameter | torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    target_dtype = materialization_dtype(param, dtype)
    if target_dtype != param.dtype:
        param = param.to(target_dtype)
    if isinstance(param, (DTensor, RaggedShardDTensor)):
        return param.full_tensor().to(device)
    return param.to(device)


def iter_materialized_parameters_by_stage(
    model: ModelWithModuleFqnToIndexMapping,
    *,
    device: torch.device,
    skip_fqns: Collection[str] = (),
    include_buffers: bool = False,
    dtype: torch.dtype | None = None,
) -> Iterator[tuple[int, dict[str, torch.Tensor]]]:
    """Materialize parameters one stage at a time; ``skip_fqns`` are left out of the stage.

    ``include_buffers`` also yields persistent buffers, which stages list alongside parameters.
    ``dtype`` casts floating parameters with two or more dims before they are gathered; persistent
    buffers keep their dtype.
    """
    named_tensors = cast("dict[str, torch.Tensor]", get_model_state_dict(model))
    index_to_fqns = model.index_to_fqns_mapping
    parameter_names = frozenset(name for name, _ in get_named_parameters(cast("torch.nn.Module", model)))
    if not include_buffers:
        named_tensors = {name: tensor for name, tensor in named_tensors.items() if name in parameter_names}
    skipped = frozenset(skip_fqns)

    with torch.no_grad():
        for index in sorted(index_to_fqns):
            yield (
                index,
                {
                    fqn: _materialize_parameter(
                        named_tensors[fqn],
                        device=device,
                        dtype=dtype if fqn in parameter_names else None,
                    )
                    for fqn in index_to_fqns[index]
                    if fqn in named_tensors and fqn not in skipped
                },
            )


def iter_hf_state_dict_by_stage(
    model: ModelWithModuleFqnToIndexMapping,
    *,
    device: torch.device,
    split_row_sharded: bool = True,
    include_buffers: bool = False,
    dtype: torch.dtype | None = None,
) -> Iterator[tuple[int, dict[str, torch.Tensor]]]:
    """Yield ``(stage_index, hf_state_dict)`` entries one stage at a time.

    With ``split_row_sharded`` (the default), row-sharded PLE tables are not gathered with
    their stage: after the stage's other parameters, each HF part of such a table is
    assembled from its owner rows and yielded as a single-entry dict under the same stage
    index, so a stage index can repeat. ``split_row_sharded=False`` keeps one dict per
    stage with the whole table gathered on every rank. ``dtype`` casts floating parameters with
    two or more dims, tables included, before they are gathered; persistent buffers keep their dtype.
    """
    assert isinstance(model, torch.nn.Module)
    assert isinstance(model, ModuleWithHFStateDictAdapter)
    index_to_fqns = model.index_to_fqns_mapping
    views_by_stage: dict[int, dict[str, ShardedTensor]] = {}
    native_keys: set[str] = set()
    if split_row_sharded:
        state = cast("dict[str, torch.Tensor]", get_model_state_dict(model))
        for index in sorted(index_to_fqns):
            native, views = hf_row_sharded_embedding_views(
                model, {fqn: state[fqn] for fqn in index_to_fqns[index] if fqn in state}
            )
            native_keys.update(native)
            views_by_stage[index] = views
    for index, stage_state in iter_materialized_parameters_by_stage(
        model,
        device=device,
        skip_fqns=native_keys,
        include_buffers=include_buffers,
        dtype=dtype,
    ):
        canonical_stage = (
            model.convert_state_dict_to_canonical(stage_state)
            if isinstance(model, ModuleWithCanonicalStateDictAdapter)
            else stage_state
        )
        del stage_state
        hf_stage = cast(
            "dict[str, torch.Tensor]",
            model.convert_state_dict_to_hf(canonical_stage),
        )
        del canonical_stage
        yield index, hf_stage
        del hf_stage
        for key, view in views_by_stage.get(index, {}).items():
            rows = _gather_sharded_tensor(view, device=device, dtype=dtype)
            yield index, {key: rows}
            del rows


def hf_export_dtype(tensor: torch.Tensor, *, is_buffer: bool) -> torch.dtype:
    return torch.bfloat16 if not is_buffer and tensor.is_floating_point() else tensor.dtype


def hf_buffer_fqns(model: ModelWithModuleFqnToIndexMapping) -> frozenset[str]:
    assert isinstance(model, ModuleWithHFStateDictAdapter)
    state = dict(get_named_buffers(cast("torch.nn.Module", model), persistent=True))
    if isinstance(model, ModuleWithCanonicalStateDictAdapter):
        state = model.convert_state_dict_to_canonical(state)
    return frozenset(model.convert_state_dict_to_hf(state))


__all__ = [
    "iter_hf_state_dict_by_stage",
    "iter_materialized_parameters_by_stage",
]
