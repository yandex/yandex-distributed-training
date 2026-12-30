"""Ulysses context parallelism for sparse attention over selected blocks."""

from dataclasses import replace
from typing import cast

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed._functional_collectives import (
    all_to_all_single_autograd,
    wait_tensor,
)
from torch.distributed.device_mesh import DeviceMesh

from ydt_core.distributed.context_parallel.ulysses import split_cat, wait_tensors
from ydt_core.nn.modules.attention.sdpa import repeat_heads
from ydt_core.nn.modules.attention.sparse_attention.selection import SparseSelection
from ydt_core.nn.modules.attention.sparse_attention.sparse_sdpa import SparseSDPABase


class UlyssesSparseSDPA(SparseSDPABase):
    """Run sparse attention on head shards using the completed indexer selection."""

    def __init__(
        self,
        sdpa_impl: SparseSDPABase,
        cp_mesh: DeviceMesh,
        comm_group: dist.ProcessGroup | None = None,
        *,
        top_k: int,
    ) -> None:
        super().__init__(sdpa_impl.config)
        self.sdpa_impl = sdpa_impl
        self.group = cp_mesh.get_group() if comm_group is None else comm_group
        self.world_size = self.group.size()
        self.rank = self.group.rank()
        if self.n_heads % self.world_size:
            raise ValueError(
                "Sparse Ulysses query heads must be divisible by CP degree"
            )
        if max(self.n_kv_heads, self.world_size) % min(
            self.n_kv_heads, self.world_size
        ):
            raise ValueError(
                "Sparse Ulysses KV heads and CP degree must divide one another"
            )
        self.sdpa_impl.n_heads = self.n_heads // self.world_size
        self.sdpa_impl.n_kv_heads = max(1, self.n_kv_heads // self.world_size)
        self.top_k = top_k

    def _gather_selection(self, selection: SparseSelection) -> SparseSelection:
        padding = self.top_k - selection.block_starts.shape[1]
        if padding < 0:
            raise ValueError("Sparse selection exceeds the configured indexer budget")
        blocks = torch.nn.functional.pad(
            selection.block_starts, (0, padding), value=-selection.selection_block_size
        )
        indices = torch.nn.functional.pad(selection.indices, (0, padding), value=-1)
        metadata = torch.cat(
            (
                blocks,
                indices.to(blocks.dtype),
                selection.tail_starts[:, None],
                selection.tail_lengths[:, None],
                selection.query_sample_ids[:, None],
            ),
            dim=1,
        )
        gathered = metadata.new_empty(
            (metadata.shape[0] * self.world_size, metadata.shape[1])
        )
        dist.all_gather_single(gathered, metadata, group=self.group)
        return replace(
            selection,
            indices=gathered[:, self.top_k : 2 * self.top_k],
            block_starts=gathered[:, : self.top_k],
            query_sample_ids=gathered[:, -1],
            tail_starts=gathered[:, -3],
            tail_lengths=gathered[:, -2],
            query_start=0,
        )

    def __call__(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        selection: SparseSelection,
        *,
        scale: float,
    ) -> Tensor:
        if k.shape != v.shape or k.shape[0] * self.world_size != int(
            selection.sequence_data.offsets_cpu[-1]
        ):
            raise ValueError("Sparse Ulysses requires equal contiguous KV shards")
        local_tokens = q.shape[0]
        if (
            k.shape[0] != local_tokens
            or selection.query_start != self.rank * local_tokens
        ):
            raise ValueError("Sparse Ulysses queries must match the local CP shard")
        selection = self._gather_selection(selection)
        exchanged = []
        for arg in (q, k, v):
            heads = arg.shape[1]
            tensor = repeat_heads(arg, max(1, self.world_size // heads))
            packed = split_cat(tensor, max(1, heads // self.world_size), 1, 0)
            exchanged.append(all_to_all_single_autograd(packed, None, None, self.group))
        q, k, v = wait_tensors(exchanged)
        output = self.sdpa_impl(q, k, v, selection, scale=scale)
        local_output = all_to_all_single_autograd(
            output.contiguous(), None, None, self.group
        )
        if not torch.compiler.is_compiling():
            local_output = cast("Tensor", wait_tensor(local_output))  # type: ignore[no-untyped-call]
        return split_cat(local_output, local_tokens, 0, 1)
