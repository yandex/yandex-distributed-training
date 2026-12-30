from __future__ import annotations

from math import prod
from typing import Literal

import torch

from ._packing import PreparedRoutes, prepare_routes
from ._runtime import Architecture, attention
from .validation import validate_qkv

Backend = Literal["auto", "sm90", "sm100"]


def _resolve_backend(device: torch.device, backend: Backend) -> Architecture:
    if backend == "auto":
        major, minor = torch.cuda.get_device_capability(device)
        if major == 9:  # noqa: PLR2004
            return "sm90"
        if major == 10:  # noqa: PLR2004
            return "sm100"
        raise RuntimeError(f"Unsupported CUDA capability {major}.{minor}")
    if backend not in ("sm90", "sm100"):
        raise ValueError(f"Unknown backend: {backend}")
    return backend


def sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor | PreparedRoutes,
    group_size: int | None = None,
    *,
    include_partial_group: bool | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_kv: torch.Tensor | None = None,
    query_offset: int | None = None,
    softmax_scale: float | None = None,
    backend: Backend = "auto",
) -> torch.Tensor:
    r"""Compute sparse attention from document-local IDs or prepared routes.

    All heads of a query share its selection. For tensor inputs, IDs start
    at zero in each document. Negative IDs, future positions and duplicates are
    ignored. An empty selection produces zero output and zero gradients.

    For chunked prefill, K/V must include the current chunk. By default, the
    last query aligns with the last key in each document. With two queries
    and five keys, the first query can select keys 0 through 3 and the second
    can select keys 0 through 4.

    Args:
        query (torch.Tensor): Query embeddings of dtype ``torch.bfloat16``.
        key (torch.Tensor): Key embeddings with the same dtype as ``query``.
        value (torch.Tensor): Value embeddings with the same shape and dtype as ``key``.
        indices (torch.Tensor or PreparedRoutes): Document-local token or group IDs
            of dtype ``torch.int32`` or ``torch.int64``. Omit routing arguments
            for :class:`PreparedRoutes`. Wrap compact YDT rows with
            :meth:`PreparedRoutes.from_packed` first. Passing them directly
            would interpret the count and tail metadata as IDs.
        group_size (int, optional): Number of consecutive K/V tokens per ID.
            With ``group_size=4``, ID 1 selects tokens 4 through 7. Default: 1.

    Keyword Args:
        include_partial_group (bool, optional): Include the visible prefix of
            the current incomplete group even if its ID is absent. Complete
            groups always require an explicit ID. Default: ``True``.
        cu_seqlens_q (torch.Tensor, optional): Cumulative query lengths for packed
            documents, starting at zero and ending at the total query count.
        cu_seqlens_kv (torch.Tensor, optional): Cumulative K/V lengths for the same
            documents. Defaults to ``cu_seqlens_q``. Each document must have
            at least as many keys as queries.
        query_offset (int, optional): Position of the first query in each
            unpacked sequence. Defaults to ``S - T``.
            Omit for packed inputs, which infer an offset per document.
        softmax_scale (float, optional): Python scalar applied to attention
            scores before softmax. Default: :math:`1 / \sqrt{D}`.
        backend (str, optional): Select ``"sm90"`` or ``"sm100"``, or detect the
            architecture with ``"auto"`` (default).

    Returns:
        torch.Tensor: Attention output with the shape, dtype and device of ``query``.

    Shape:
        - Query: ``(T, Hq, D)`` or ``(B, T, Hq, D)``.
        - Key and value: ``(S, Hkv, D)`` or ``(B, S, Hkv, D)``.
        - IDs: ``(T, K)`` or ``(B, T, K)``, with up to ``K`` IDs per query.
        - Packed inputs omit ``B``. Both boundary arrays have shape
          ``(num_documents + 1,)`` and dtype ``torch.int32`` or ``torch.int64``.
        - ``Hq`` must be divisible by ``Hkv``. The head dimension ``D`` must be
          32, 64, 128 or 256.

    .. note::
        Keep Q, K, V, indices and boundaries on the current CUDA device.
        The API does not transfer or cast inputs. Backward computes first-order
        gradients for Q, K and V using nondeterministic atomic adds.

    .. warning::
        Use nondecreasing document boundaries. Invalid boundary values raise
        ``ValueError`` on CPU and empty all selections on CUDA.

    Examples::

        >>> import torch
        >>> opts = dict(device="cuda", dtype=torch.bfloat16, requires_grad=True)
        >>> q = torch.randn(2, 8, 4, 128, **opts)
        >>> k = torch.randn(2, 8, 1, 128, **opts)
        >>> v = torch.randn_like(k, requires_grad=True)
        >>> ids = torch.tensor([0, 1], device="cuda").expand(2, 8, 2)
        >>> out = sparse_attention(q, k, v, ids, group_size=4)
        >>> out.shape
        torch.Size([2, 8, 4, 128])
        >>> out.float().square().mean().backward()

        >>> # Two queries for five keys, then one query for seven keys.
        >>> q = torch.zeros(3, 1, 128, device="cuda", dtype=torch.bfloat16)
        >>> k = q.new_zeros(12, 1, 128)
        >>> values = torch.arange(12, device=q.device, dtype=q.dtype)
        >>> v = values[:, None, None].expand_as(k)
        >>> ids = torch.tensor([[3, 4], [3, 4], [0, 6]], device="cuda")
        >>> out = sparse_attention(
        ...     q, k, v, ids,
        ...     cu_seqlens_q=torch.tensor([0, 2, 3], device="cuda"),
        ...     cu_seqlens_kv=torch.tensor([0, 5, 12], device="cuda"),
        ... )
        >>> out[:, 0, 0].tolist()
        [3.0, 3.5, 8.0]
    """
    ids = indices._packed if isinstance(indices, PreparedRoutes) else indices
    validate_qkv(query, key, value, ids)
    if isinstance(softmax_scale, torch.Tensor):
        raise TypeError("Pass softmax_scale as a Python number to avoid a host read")
    if softmax_scale is None:
        softmax_scale = query.shape[-1] ** -0.5

    if isinstance(indices, PreparedRoutes):
        if (
            group_size is not None
            or include_partial_group is not None
            or cu_seqlens_q is not None
            or cu_seqlens_kv is not None
            or query_offset is not None
        ):
            raise ValueError(
                "Prepared routes already specify grouping and query positions"
            )
        routes = indices
    else:
        if indices.shape[:-1] != query.shape[:-2]:
            raise ValueError("Expected one row of IDs for each query")
        if include_partial_group is None:
            include_partial_group = True

        routes = prepare_routes(
            indices,
            1 if group_size is None else group_size,
            include_partial_group=include_partial_group,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_kv=cu_seqlens_kv,
            kv_len=key.shape[-3],
            query_offset=query_offset,
        )

    packed = routes._packed
    if routes._kv_shape != key.shape[:-2] or packed.shape[0] != prod(query.shape[:-2]):
        raise ValueError("Prepared routes must match the query and K/V layout")

    backend = _resolve_backend(query.device, backend)
    batch_shape = query.shape if query.ndim == 4 else None  # noqa: PLR2004
    if batch_shape is not None:
        query, key, value = (t.flatten(0, 1) for t in (query, key, value))

    output = attention(
        query,
        key,
        value,
        packed,
        routes._group_size,
        backend,
        softmax_scale,
        presorted=not routes._from_indexer,
    )
    return output.view(batch_shape) if batch_shape is not None else output
