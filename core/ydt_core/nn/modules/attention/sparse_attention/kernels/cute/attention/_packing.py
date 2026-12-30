# ruff: noqa: N803, N806, PLR2004
"""Canonicalize per-document IDs before the attention kernels see them."""

from dataclasses import dataclass, field
from math import prod

import torch
import triton
import triton.language as tl

from .routing import MASK_GROUP_SIZE

_INT_MAX = 2**31 - 1
_INTEGER_DTYPES = (torch.int32, torch.int64)


@dataclass(frozen=True, slots=True, eq=False)
class PreparedRoutes:
    """Reusable K/V selection from local IDs or compact indexer rows.

    Pass this object as ``indices`` to :func:`sparse_attention`. Different
    layers can share it when their IDs, grouping, query positions and
    document boundaries agree. Prepare new routes if any of these change.

    Use :meth:`to` to move a selection prepared on the CPU to the GPU.
    """

    _packed: torch.Tensor = field(repr=False)
    _group_size: int
    _kv_shape: tuple[int, ...]
    _from_indexer: bool = False

    @classmethod
    def from_packed(
        cls, packed: torch.Tensor, group_size: int, *, kv_len: int
    ) -> "PreparedRoutes":
        """Wrap YDT's compact rows without copying or sorting the tensor.

        Each int32 row has up to K absolute K/V starts followed by the valid
        count, tail start and tail length. The first count starts can be in
        any order. The caller guarantees disjoint, visible groups and a tail
        shorter than one group, all within the supplied K/V.

        For a query at position 10 and groups of four, local IDs ``[0, 1]``
        select the same tokens as the following compact row::

            group starts   count   tail start   tail length
              [0, 4,         2,        8,           3]

        Only kernels that merge sorted rows need to sort these starts.
        """
        if packed.ndim != 2 or packed.shape[1] <= 3 or packed.dtype != torch.int32:
            raise ValueError(
                "Expected int32 routes of shape [query_tokens, group_capacity + 3]"
            )
        if type(group_size) is not int or group_size <= 0:
            raise ValueError("group_size must be a positive integer")
        if type(kv_len) is not int or kv_len <= 0:
            raise ValueError("kv_len must be a positive integer")
        return cls(packed, group_size, (kv_len,), _from_indexer=True)

    def to(
        self, device: torch.device | str, *, non_blocking: bool = False
    ) -> "PreparedRoutes":
        """Return the selection on the requested device.

        Args:
            device (torch.device or str): Destination device.

        Keyword Args:
            non_blocking (bool, optional): If ``True``, attempt the transfer
                asynchronously with respect to the host. Default: ``False``.

        Returns:
            PreparedRoutes: The same selection on ``device``.
        """
        return PreparedRoutes(
            self._packed.to(device=device, non_blocking=non_blocking),
            self._group_size,
            self._kv_shape,
            self._from_indexer,
        )


@triton.jit(do_not_specialize=["DOCS", "N", "S", "SQ", "SKV"])  # type: ignore[misc]
def _check_boundaries(
    Q: tl.tensor,
    KV: tl.tensor,
    Valid: tl.tensor,
    DOCS: tl.tensor,
    N: tl.tensor,
    S: tl.tensor,
    SQ: tl.tensor,
    SKV: tl.tensor,
    BLOCK: tl.constexpr,
) -> None:
    """Check all documents on the GPU before any row consumes their bounds."""
    SQ, SKV = SQ.to(tl.int64), SKV.to(tl.int64)
    ok = (tl.load(Q) == 0) & (tl.load(Q + DOCS * SQ) == N)
    if KV is not None:
        ok &= (tl.load(KV) == 0) & (tl.load(KV + DOCS * SKV) == S)

    for begin in range(0, DOCS, BLOCK):
        i = begin + tl.arange(0, BLOCK)
        a = tl.load(Q + i * SQ, i < DOCS, 0)
        z = tl.load(Q + (i + 1) * SQ, i < DOCS, 0)
        valid = (a >= 0) & (a <= z) & (z <= N)
        if KV is not None:
            b = tl.load(KV + i * SKV, i < DOCS, 0)
            e = tl.load(KV + (i + 1) * SKV, i < DOCS, 0)
            valid &= (b >= 0) & (b <= e) & (e <= S) & (e - b >= z - a)
        ok &= tl.min(valid.to(tl.int32), 0) != 0

    tl.store(Valid, ok)


@triton.jit  # type: ignore[misc]
def _document_range(
    row: tl.tensor,
    Q: tl.tensor,
    KV: tl.tensor,
    Valid: tl.tensor,
    DOCS: tl.tensor,
    SQ: tl.tensor,
    SKV: tl.tensor,
) -> tuple[tl.tensor, tl.tensor]:
    # Upper bound over the interior Q boundaries skips empty documents.
    SQ, SKV = SQ.to(tl.int64), SKV.to(tl.int64)
    lo, hi = 0, DOCS
    while lo + 1 < hi:
        mid = lo + (hi - lo) // 2
        right = tl.load(Q + mid * SQ) <= row
        lo = tl.where(right, mid, lo)
        hi = tl.where(right, hi, mid)

    if KV is None:
        first = tl.load(Q + lo * SQ)
        end = row + 1
    else:
        first = tl.load(KV + lo * SKV)
        remaining = tl.load(Q + hi * SQ) - row - 1
        end = tl.load(KV + hi * SKV) - remaining

    valid = tl.load(Valid) != 0
    return tl.where(valid, first, 0).to(tl.int32), tl.where(valid, end, 0).to(tl.int32)


@triton.jit(
    do_not_specialize=[
        "Q_LEN",
        "KV_LEN",
        "OFFSET",
        "DOCS",
        "SQ",
        "SKV",
        "B_STRIDE",
        "T_STRIDE",
        "K_STRIDE",
    ]
)  # type: ignore[misc]
def _pack_rows(
    Ids: tl.tensor,
    Q: tl.tensor,
    KV: tl.tensor,
    Valid: tl.tensor,
    Out: tl.tensor,
    Q_LEN: tl.tensor,
    KV_LEN: tl.tensor,
    OFFSET: tl.tensor,
    DOCS: tl.tensor,
    SQ: tl.tensor,
    SKV: tl.tensor,
    B_STRIDE: tl.tensor,
    T_STRIDE: tl.tensor,
    K_STRIDE: tl.tensor,
    K: tl.constexpr,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
    BATCHED: tl.constexpr,
    CONTIGUOUS: tl.constexpr,
    PARTIAL: tl.constexpr,
) -> None:
    """Pack one query's complete groups and optional causal tail into one row.

    For a document starting at zero, group size 4 and two final queries::

        query   local IDs       absolute starts    count   tail (start, length)
        q0 @10  [1, 0,  1, -1]  [0, 4, -1, -1]       2         (8, 3)
        q1 @11  [2, 1, -1, -1]  [4, 8, -1, -1]       2        (12, 0)

    Token 8 is in q0's tail and in q1's complete group. Only the complete
    group starts participate in the merge across queries.
    """
    row = tl.program_id(0)
    if BATCHED:
        batch, local = row // Q_LEN, row % Q_LEN
    else:
        batch, local = 0, row

    if Q is not None:
        first, end = _document_range(row, Q, KV, Valid, DOCS, SQ, SKV)
    else:
        first = batch * KV_LEN
        end = first + local + OFFSET + 1
    n = (end - first) // R
    tail = first + n * R

    cols = tl.arange(0, BLOCK)
    if CONTIGUOUS:
        ids = tl.load(Ids + row * K + cols, cols < K, -1)
    else:
        base = Ids + local.to(tl.int64) * T_STRIDE
        if BATCHED:
            base += batch.to(tl.int64) * B_STRIDE
        ids = tl.load(base + cols.to(tl.int64) * K_STRIDE, cols < K, -1)

    # Check int64 IDs before narrowing. A sentinel sorts padding after all groups.
    values = tl.sort(tl.where((ids >= 0) & (ids < n), ids, 2147483647).to(tl.int32))
    prev = tl.gather(values, tl.maximum(cols - 1, 0), 0)
    keep = (values != 2147483647) & ((cols == 0) | (values != prev))
    rank = tl.cumsum(keep.to(tl.int32), 0)

    # Valid entries grow from the left, padding from the right. No store aliases.
    dst = tl.where(keep, rank - 1, K - 1 - cols + rank)
    out = Out + row * (K + 3)
    tl.store(out + dst, tl.where(keep, first + R * values, -1), cols < K)
    tl.store(out + K, tl.sum(keep.to(tl.int32), 0))
    tl.store(out + K + 1, tail)
    tl.store(out + K + 2, end - tail if PARTIAL else 0)


def _cpu_document_ranges(
    n: int, q: torch.Tensor, kv: torch.Tensor | None, kv_len: int
) -> tuple[torch.Tensor, torch.Tensor]:
    valid = (q[0] == 0) & (q[-1] == n) & (q[1:] >= q[:-1]).all()
    if kv is not None:
        valid &= (kv[0] == 0) & (kv[-1] == kv_len) & (kv[1:] >= kv[:-1]).all()
        valid &= ((kv[1:] - kv[:-1]) >= (q[1:] - q[:-1])).all()
    if not valid:
        raise ValueError("Invalid boundaries or a query longer than its K/V document")

    rows = torch.arange(n, dtype=q.dtype, device=q.device)
    doc = torch.searchsorted(q[1:-1], rows, right=True)
    if kv is None:
        return q[doc], rows + 1
    return kv[doc], kv[doc + 1] - (q[doc + 1] - rows - 1)


@torch.library.custom_op("ydt::sm100_pack_routes", mutates_args=())
def _pack(
    ids: torch.Tensor,
    group_size: int,
    partial: bool,
    kv_len: int,
    offset: int,
    cu_q: torch.Tensor | None,
    cu_kv: torch.Tensor | None,
) -> torch.Tensor:
    q_len, k = ids.shape[-2:]
    n = prod(ids.shape[:-1])
    if ids.is_cuda and ids.device.index != torch.cuda.current_device():
        raise ValueError("Use the current CUDA device for route preparation")

    out = ids.new_empty((n, k + 3), dtype=torch.int32)
    if ids.is_cuda:
        docs = cu_q.numel() - 1 if cu_q is not None else 0
        sq = cu_q.stride(0) if cu_q is not None else 0
        skv = cu_kv.stride(0) if cu_kv is not None else 0

        valid = None
        if cu_q is not None:
            valid = ids.new_empty((), dtype=torch.int32)
            _check_boundaries[(1,)](cu_q, cu_kv, valid, docs, n, kv_len, sq, skv, 256)

        block = max(2, triton.next_power_of_2(k))
        _pack_rows[(n,)](
            ids,
            cu_q,
            cu_kv,
            valid,
            out,
            q_len,
            kv_len,
            offset,
            docs,
            sq,
            skv,
            ids.stride(0) if ids.ndim == 3 else 0,
            ids.stride(-2),
            ids.stride(-1),
            k,
            group_size,
            block,
            ids.ndim == 3,
            ids.is_contiguous(),
            partial,
            num_warps=1 if block <= 512 else 4,
        )
        return out

    ids = ids.flatten(0, -2)
    if cu_q is not None:
        first, end = _cpu_document_ranges(n, cu_q, cu_kv, kv_len)
    else:
        positions = torch.arange(n, device=ids.device)
        first = (positions // q_len) * kv_len
        end = first + positions % q_len + offset + 1

    count = (end - first) // group_size
    tail = first + count * group_size
    out[:, k + 1] = tail
    out[:, k + 2] = end - tail if partial else 0

    # Keep temporary sorts bounded even for long, recorded routes.
    chunk = max(1, (1 << 20) // k)
    for begin in range(0, n, chunk):
        rows = slice(begin, begin + chunk)
        x = ids[rows]
        valid = (x >= 0) & (x < count[rows, None])
        groups = torch.where(valid, x, _INT_MAX).sort(1).values
        unique = groups != _INT_MAX
        unique[:, 1:] &= groups[:, 1:] != groups[:, :-1]

        absolute = first[rows, None] + groups * group_size
        dense = torch.where(unique, absolute, _INT_MAX).sort(1).values
        out[rows, :k] = dense.masked_fill(dense == _INT_MAX, -1)
        out[rows, k] = unique.sum(1)

    return out


@_pack.register_fake
def _pack_fake(
    ids: torch.Tensor,
    group_size: int,
    partial: bool,
    kv_len: int,
    offset: int,
    cu_q: torch.Tensor | None,
    cu_kv: torch.Tensor | None,
) -> torch.Tensor:
    n, k = prod(ids.shape[:-1]), ids.shape[-1]
    return ids.new_empty((n, k + 3), dtype=torch.int32)


def _validate_boundaries(
    indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_kv: torch.Tensor | None,
    kv_len: int | None,
    query_offset: int | None,
) -> None:
    q_len = indices.shape[-2]
    if cu_seqlens_kv is not None and (cu_seqlens_q is None or kv_len is None):
        raise ValueError("cu_seqlens_kv requires cu_seqlens_q and kv_len=key.shape[0]")
    for bounds in (cu_seqlens_q, cu_seqlens_kv):
        if bounds is None:
            continue
        if bounds.device != indices.device:
            raise ValueError("Boundaries and IDs must be on the same device")
        if (
            bounds.ndim != 1
            or bounds.numel() < 2
            or bounds.dtype not in _INTEGER_DTYPES
        ):
            raise ValueError("Expected int32 or int64 cumulative document boundaries")

    if cu_seqlens_q is not None:
        if cu_seqlens_kv is not None and cu_seqlens_q.shape != cu_seqlens_kv.shape:
            raise ValueError("Q and K/V boundaries must have the same shape")
        if indices.ndim != 2 or query_offset is not None:
            raise ValueError("Packed inputs require [T, K] IDs and no query_offset")
        if cu_seqlens_kv is None and kv_len is not None and kv_len != q_len:
            raise ValueError(
                "Packed prefill with different lengths requires cu_seqlens_kv"
            )


def prepare_routes(
    indices: torch.Tensor,
    group_size: int = 1,
    *,
    include_partial_group: bool = True,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_kv: torch.Tensor | None = None,
    kv_len: int | None = None,
    query_offset: int | None = None,
) -> PreparedRoutes:
    """Prepare a reusable selection of K/V tokens for :func:`sparse_attention`.

    IDs are local to each document. A group ID selects its entire group once
    all its tokens are visible. Negative, future and duplicate IDs are ignored.

    Args:
        indices (torch.Tensor): One row of IDs per query, of dtype ``torch.int32``
            or ``torch.int64``, on CPU or CUDA.
        group_size (int, optional): Number of tokens per group. A value of 1
            makes each ID a token position. Default: 1.

    Keyword Args:
        include_partial_group (bool, optional): Automatically include the
            visible tokens of the current unfinished group. Default: ``True``.
        cu_seqlens_q (torch.Tensor, optional): Cumulative query lengths for packed
            documents. Boundaries must start at zero, be nondecreasing and end
            at the total number of queries.
        cu_seqlens_kv (torch.Tensor, optional): Corresponding K/V boundaries ending
            at ``kv_len``. Defaults to ``cu_seqlens_q``. Each document must have
            at least as many keys as queries.
        kv_len (int, optional): Pass ``key.size(-3)`` for chunked prefill. This
            is the length per batch entry or the total packed length. Required
            with ``cu_seqlens_kv``. Otherwise defaults to the query length plus
            any explicit offset.
        query_offset (int, optional): First query position in each unpacked
            sequence. By default queries align to the end of their K/V sequence.
            Omit this argument for packed inputs.

    Returns:
        PreparedRoutes: A selection on the device of ``indices``.

    Shape:
        - IDs: ``(T, K)`` or ``(B, T, K)`` for ``K`` slots per query.
        - Packed inputs use ``(T, K)`` IDs and boundary arrays of shape
          ``(num_documents + 1,)`` with dtype ``torch.int32`` or ``torch.int64``.

    .. note::
        Supply all boundary arrays on the same device as ``indices``.
        Invalid boundary values raise ``ValueError`` on the CPU.
        On CUDA they produce empty selections for the entire call without
        synchronizing with the host.

    Example::

        >>> import torch
        >>> # The queries are at positions 10 and 11. Both select tokens 4 to 7.
        >>> ids = torch.tensor([[1, 0, 1, -1], [2, 1, -1, -1]])
        >>> routes = prepare_routes(ids, group_size=4, kv_len=12)
        >>> # The first query sees 8 to 10 as a tail. The second selects group 2.
        >>> routes = routes.to("cuda")
    """
    if (
        indices.ndim not in (2, 3)
        or not all(indices.shape)
        or indices.dtype not in _INTEGER_DTYPES
    ):
        raise ValueError("Expected nonempty int32 or int64 IDs [T, K] or [B, T, K]")
    if type(group_size) is not int or not 1 <= group_size <= _INT_MAX:
        raise ValueError("group_size must be a positive int32")
    if type(include_partial_group) is not bool:
        raise ValueError("include_partial_group must be a bool")

    batch = indices.shape[0] if indices.ndim == 3 else 1
    q_len, capacity = indices.shape[-2:]

    _validate_boundaries(indices, cu_seqlens_q, cu_seqlens_kv, kv_len, query_offset)
    if query_offset is not None and type(query_offset) is not int:
        raise ValueError("query_offset must be an integer")
    if kv_len is None:
        kv_len = q_len + (query_offset or 0)
    if type(kv_len) is not int or not q_len <= kv_len <= _INT_MAX // batch:
        raise ValueError("K/V must cover all queries and fit within int32 positions")
    offset = kv_len - q_len if query_offset is None else query_offset
    if not 0 <= offset <= kv_len - q_len:
        raise ValueError("Query slice must fit in K/V")

    if (
        batch * q_len * (capacity + 3) > _INT_MAX
        or (capacity + 1) * group_size * MASK_GROUP_SIZE > _INT_MAX
    ):
        raise ValueError("Route offsets must fit in int32")

    packed = _pack(
        indices,
        group_size,
        include_partial_group,
        kv_len,
        offset,
        cu_seqlens_q,
        cu_seqlens_kv,
    )
    return PreparedRoutes(packed, group_size, (*indices.shape[:-2], kv_len))
