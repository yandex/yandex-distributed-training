from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as functional
from torch.distributed._functional_collectives import all_to_all_single, wait_tensor
from torch.distributed.tensor import DTensor, Shard, distribute_tensor

from ydt_core.nn.modules.embedding import TokenEmbedding

if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh


def _all_to_all(
    tensor: torch.Tensor,
    recv_counts: list[int] | None,
    send_counts: list[int] | None,
    group: torch.distributed.ProcessGroup,
) -> torch.Tensor:
    return cast(
        "torch.Tensor",
        wait_tensor(  # type: ignore[no-untyped-call]
            all_to_all_single(tensor.contiguous(), recv_counts, send_counts, group),
        ),
    )


class AllToAll(torch.autograd.Function):
    """Exchange vectors; backward exchanges their gradients in reverse."""

    @staticmethod
    def forward(
        ctx: Any,
        tensor: torch.Tensor,
        recv_counts: list[int],
        send_counts: list[int],
        group: torch.distributed.ProcessGroup,
    ) -> torch.Tensor:
        ctx.send_counts = send_counts
        ctx.recv_counts = recv_counts
        ctx.group = group
        return _all_to_all(tensor, recv_counts, send_counts, group)

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None]:
        return (
            _all_to_all(grad_output, ctx.send_counts, ctx.recv_counts, ctx.group),
            None,
            None,
            None,
        )


class VocabParallelEmbedding(TokenEmbedding):
    """Persistent row sharding; All-to-All only exchanges requested IDs and rows.

    As with EP experts, FSDP owns the sharded parameter and exposes a DTensor
    during forward. Gradient normalization belongs to that FSDP wrapper.
    """

    def __init__(
        self,
        embedding: TokenEmbedding,
        device_mesh: DeviceMesh,
    ) -> None:
        if device_mesh.ndim != 1:
            raise ValueError("Vocab-parallel embedding requires a 1D mesh")
        if embedding.scale_grad_by_freq or embedding.max_norm is not None:
            raise ValueError(
                "Vocab-parallel embedding does not support scale_grad_by_freq or max_norm"
            )
        if isinstance(embedding.weight, DTensor):
            raise RuntimeError("Embedding weight is already distributed")

        self.initialization = embedding.initialization
        # The source already owns the weights; do not allocate another full table.
        nn.Embedding.__init__(
            self,
            num_embeddings=embedding.num_embeddings,
            embedding_dim=embedding.embedding_dim,
            # Every row is a trainable hash bin, including token padding IDs.
            padding_idx=None,
            norm_type=embedding.norm_type,
            sparse=embedding.sparse,
            _weight=distribute_tensor(embedding.weight, device_mesh, [Shard(0)]),
            _freeze=not embedding.weight.requires_grad,
        )
        self.train(embedding.training)
        self.group = device_mesh.get_group()
        self.world_size = device_mesh.size()
        self.chunk_size = (self.num_embeddings + self.world_size - 1) // self.world_size
        self.local_num_embeddings, _ = Shard.local_shard_size_and_offset(
            self.num_embeddings, self.world_size, device_mesh.get_local_rank()
        )

    @torch.compiler.disable()  # type: ignore[misc, no-untyped-call]
    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        flat_indices = indices.reshape(-1).to(torch.long)
        owners = torch.div(flat_indices, self.chunk_size, rounding_mode="floor")
        permutation = torch.argsort(owners, stable=True)
        send_indices = (flat_indices - owners * self.chunk_size)[permutation]

        if self.world_size > 1:
            send_counts_tensor = torch.bincount(owners, minlength=self.world_size)
            recv_counts_tensor = _all_to_all(send_counts_tensor, None, None, self.group)
            # Variable-split collectives require host lists even for GPU inputs.
            send_counts = send_counts_tensor.tolist()
            recv_counts = recv_counts_tensor.tolist()
            recv_indices = _all_to_all(
                send_indices, recv_counts, send_counts, self.group
            )
        else:
            send_counts = recv_counts = [flat_indices.numel()]
            recv_indices = send_indices

        local_weight = cast("DTensor", self.weight).to_local()
        selected = functional.embedding(recv_indices, local_weight)
        returned = (
            cast(
                "torch.Tensor",
                AllToAll.apply(selected, send_counts, recv_counts, self.group),  # type: ignore[no-untyped-call]
            )
            if self.world_size > 1
            else selected
        )
        output = returned.new_empty((flat_indices.numel(), self.embedding_dim))
        output.index_copy_(0, permutation, returned)
        return output.view(*indices.shape, self.embedding_dim)
