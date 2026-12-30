"""Document-prefix exchange and sparse attention backend."""

from dataclasses import replace

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.device_mesh import DeviceMesh

from ydt_core.distributed.context_parallel.exchange_all_to_all import (
    exchange_a2a,
    plan_a2a,
)
from ydt_core.nn.modules.attention.sparse_attention.selection import SparseSelection
from ydt_core.nn.modules.attention.sparse_attention.sparse_sdpa import SparseSDPABase


class A2ASparseSDPA(SparseSDPABase):
    def __init__(
        self,
        sdpa_impl: SparseSDPABase,
        cp_mesh: DeviceMesh,
        comm_group: dist.ProcessGroup | None = None,
    ) -> None:
        super().__init__(sdpa_impl.config)
        self.sdpa_impl = sdpa_impl
        self.group = cp_mesh.get_group() if comm_group is None else comm_group

    def __call__(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        selection: SparseSelection,
        *,
        scale: float,
    ) -> Tensor:
        if k.shape[0] != v.shape[0]:
            raise ValueError("A2A CP requires matching K/V token counts")
        plan = plan_a2a(selection.sequence_data, k.shape[0], self.group)
        if q.shape[0] != plan.local_tokens:
            raise ValueError("A2A CP queries must match the planned local token count")
        if selection.query_start != plan.prefix_start + plan.query_offset:
            raise ValueError("A2A CP selection must use global source coordinates")
        selection = replace(
            selection,
            block_starts=torch.where(
                selection.valid,
                selection.block_starts - plan.prefix_start,
                -selection.selection_block_size,
            ),
            tail_starts=selection.tail_starts - plan.prefix_start,
            query_start=plan.query_offset,
            query_sample_ids=selection.query_sample_ids - plan.first_doc,
            sequence_data=plan.sequence_data,
        )
        k, v = exchange_a2a([k, v], plan, self.group)
        return self.sdpa_impl(q, k, v, selection, scale=scale)
