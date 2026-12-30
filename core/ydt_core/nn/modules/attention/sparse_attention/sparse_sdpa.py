# flake8: noqa: F722
"""Attention backends for compressed and raw sparse-attention KV."""

import abc
from typing import TYPE_CHECKING

import torch
from beartype import beartype
from jaxtyping import Float
from torch import Tensor

from ydt_core.device import has_cuda_capability
from ydt_core.jaxtyping import jaxtyped

from .kernels.cute.attention import PreparedRoutes
from .kernels.cute.attention import sparse_attention as cute_sparse_attention
from .kernels.triton.attention.api import sparse_attention
from .kernels.triton.attention.routing import pack_routes
from .selection import SparseSelection

if TYPE_CHECKING:
    from .attention import SparseAttentionBase, SparseAttentionConfigBase


class SparseSDPABase(abc.ABC):
    """Sparse attention over local queries and source-token selections.

    Selection addresses the KV supplied to this call.
    """

    def __init__(
        self, config: "SparseAttentionConfigBase[SparseAttentionBase]"
    ) -> None:
        self.config = config
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads

    @property
    def requires_attention_mask(self) -> bool:
        return False

    @abc.abstractmethod
    def __call__(
        self,
        q: Float[Tensor, "t {self.n_heads} {self.config.head_dim}"],
        k: Float[Tensor, "kv_t {self.n_kv_heads} {self.config.head_dim}"],
        v: Float[Tensor, "kv_t {self.n_kv_heads} {self.config.head_dim}"],
        selection: SparseSelection,
        *,
        scale: float,
    ) -> Float[Tensor, "t {self.n_heads} {self.config.head_dim}"]: ...


class TritonSparseSDPA(SparseSDPABase):
    """Direct GQSA over compact selected blocks and incomplete tails."""

    @jaxtyped(typechecker=beartype)
    def __call__(
        self,
        q: Float[Tensor, "t {self.n_heads} {self.config.head_dim}"],
        k: Float[Tensor, "kv_t {self.n_kv_heads} {self.config.head_dim}"],
        v: Float[Tensor, "kv_t {self.n_kv_heads} {self.config.head_dim}"],
        selection: SparseSelection,
        *,
        scale: float,
    ) -> Float[Tensor, "t {self.n_heads} {self.config.head_dim}"]:
        assert has_cuda_capability(9, 0), (
            "Triton sparse attention requires Hopper or newer (SM90+)"
        )
        routes = pack_routes(
            selection.block_starts, selection.tail_starts, selection.tail_lengths
        )
        return sparse_attention(
            q, k, v, routes, selection.selection_block_size, softmax_scale=scale
        )


def prepare_selection(selection: SparseSelection, *, kv_len: int) -> PreparedRoutes:
    """Pack absolute K/V starts after any context-parallel exchange.

    The indexer's compressed IDs address a different tensor. Its block starts
    and tails already encode the causal mask in the supplied K/V coordinates.
    """
    packed = pack_routes(
        selection.block_starts, selection.tail_starts, selection.tail_lengths
    )
    return PreparedRoutes.from_packed(
        packed, selection.selection_block_size, kv_len=kv_len
    )


class CuTeSparseSDPA(SparseSDPABase):
    """CuTe sparse GQA on packed routes."""

    @jaxtyped(typechecker=beartype)
    def __call__(
        self,
        q: Float[Tensor, "t {self.n_heads} {self.config.head_dim}"],
        k: Float[Tensor, "kv_t {self.n_kv_heads} {self.config.head_dim}"],
        v: Float[Tensor, "kv_t {self.n_kv_heads} {self.config.head_dim}"],
        selection: SparseSelection,
        *,
        scale: float,
    ) -> Float[Tensor, "t {self.n_heads} {self.config.head_dim}"]:
        assert has_cuda_capability(9, 0), (
            "CuTe sparse attention requires Hopper or newer (SM90+)"
        )
        routes = prepare_selection(selection, kv_len=k.shape[0])
        return cute_sparse_attention(q, k, v, routes, softmax_scale=scale)


class TorchSparseSDPA(SparseSDPABase):
    """Eager sparse GQA with the same selection contract as kernel backends."""

    @jaxtyped(typechecker=beartype)
    def __call__(
        self,
        q: Float[Tensor, "t {self.n_heads} {self.config.head_dim}"],
        k: Float[Tensor, "kv_t {self.n_kv_heads} {self.config.head_dim}"],
        v: Float[Tensor, "kv_t {self.n_kv_heads} {self.config.head_dim}"],
        selection: SparseSelection,
        *,
        scale: float,
    ) -> Float[Tensor, "t {self.n_heads} {self.config.head_dim}"]:
        tokens, valid = selection.token_indices()
        support = torch.zeros(
            (q.shape[0], k.shape[0] + 1), device=q.device, dtype=torch.bool
        )
        rows = torch.arange(q.shape[0], device=q.device, dtype=torch.int32)
        support[rows[:, None], tokens.masked_fill(~valid, k.shape[0])] = True
        support = support[:, :-1]
        groups = self.n_heads // self.n_kv_heads
        keys = k.float().repeat_interleave(groups, dim=1)
        values = v.float().repeat_interleave(groups, dim=1)
        scores = torch.einsum("qhd,khd->qhk", q.float(), keys) * scale
        scores = scores.masked_fill(~support[:, None], -torch.inf)
        safe_scores = torch.where(support.any(-1)[:, None, None], scores, 0.0)
        probabilities = safe_scores.softmax(-1).masked_fill(~support[:, None], 0.0)
        return torch.einsum("qhk,khd->qhd", probabilities, values).to(q.dtype)
