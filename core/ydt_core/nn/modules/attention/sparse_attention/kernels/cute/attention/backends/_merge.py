# mypy: disable-error-code="attr-defined,index,operator,import-untyped"
# ruff: noqa: N803, PLR2004
"""Merge unsorted routes one page at a time in shared memory.

Each half of a 128-query tile has room for W = 64 * topk starts. If the
union exceeds W, place shared starts between left-only and right-only ones.
The first W entries then cover the left half, the last W the right half.
Each window can store its mask at index modulo W without collisions.
"""

import cuda.bindings.driver as cuda
import cutlass as cl
from cutlass import Int32, Int64, cute
from cutlass.base_dsl.typing import Constexpr
from cutlass.memory import SmemAllocator

from ._compact_routes import compact_routes

_THREADS = 1024
_WARPS = _THREADS // 32
_PAGE_BITS = 18
_WORDS = (1 << _PAGE_BITS) // 32
_PER_WARP = _WORDS // _WARPS

Table = tuple[cute.Tensor, cute.Tensor, cute.Tensor]
Output = tuple[cute.Tensor, cute.Tensor, Int32]


@cute.jit
def launch_merge(
    selection: tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor],
    kv_tokens: Int32,
    group: Constexpr[int],
    stream: cuda.CUstream,
    *,
    span: Constexpr[int] = 0,
    blocks: Constexpr[int] = 0,
) -> None:
    _, _, _, counts = selection
    # Hopper keeps a persistent grid. Blackwell assigns one CTA per tile.
    grid = (blocks if cl.const_expr(blocks > 0) else counts.shape[0], 1, 1)
    if cl.const_expr(blocks > 0 or group >= 64):
        merge_pages(*selection, kv_tokens, group).launch(
            grid=grid, block=(_THREADS, 1, 1), stream=stream
        )
    elif cl.const_expr(span > 0):
        compact_routes(*selection, group, span).launch(
            grid=grid, block=(_THREADS, 1, 1), stream=stream
        )


@cute.jit
def _rank(
    seen: cute.Tensor, ranks: cute.Tensor, totals: cute.Tensor, parts: Constexpr[int]
) -> tuple[cute.Tensor, cute.Tensor]:
    """Compute each word's rank within its warp, then scan the warp totals."""
    tid, _, _ = cute.arch.thread_idx()
    lane, warp = tid % 32, tid // 32
    running = cute.make_rmem_tensor(parts, Int32)
    running.fill(0)
    for i in cl.range(_PER_WARP // 32, unroll=2):
        idx = warp * _PER_WARP + i * 32 + lane
        a, b = seen[idx], Int32(0)
        if cl.const_expr(parts == 3):
            b = Int32(seen[_WORDS + idx])
        words = (a & ~b, a & b, b & ~a)
        for part in cl.range_constexpr(parts):
            n = Int32(cute.arch.popc(words[part]))
            scan = n
            for shift in cl.range_constexpr(5):
                prev = cute.arch.shuffle_sync_up(scan, 1 << shift)
                if lane >= (1 << shift):
                    scan += prev
            ranks[part * _WORDS + idx] = cl.Int16(running[part] + scan - n)
            running[part] += cute.arch.warp_redux_sync(n, "add")
    if lane == 0:
        for part in cl.range_constexpr(parts):
            totals[part * _WARPS + warp] = running[part]
    cute.arch.sync_threads()

    before = cute.make_rmem_tensor(parts, Int32)
    for part in cl.range_constexpr(parts):
        value = totals[part * _WARPS + lane]
        before[part] = cute.arch.warp_redux_sync(value * Int32(lane < warp), "add")
        running[part] = cute.arch.warp_redux_sync(value, "add")
    return before, running


@cute.jit
def _scatter(
    output: Output,
    table: Table,
    count: Int32,
    owner: Int32,
    start: Int32,
    halves: Constexpr[int],
) -> None:
    starts, masks, block = output
    seen, ranks, bases = table
    width = masks.shape[1]
    idx = (start >> 5) & (_WORDS - 1)
    bit = Int32(1) << (start & 31)
    half = owner // 64
    a = seen[idx]
    active, rank, part = a, Int32(ranks[idx]), Int32(0)
    elected = half == 0
    if cl.const_expr(halves == 2):
        b = seen[_WORDS + idx]
        elected = (half == 0) or (a & bit) == 0
        if count <= width:
            active = a | b
            rank += ranks[_WORDS + idx] + ranks[2 * _WORDS + idx]
        elif (a & b & bit) != 0:
            active, rank, part = a & b, Int32(ranks[_WORDS + idx]), Int32(1)
        elif half == 1:
            active, rank, part = b & ~a, Int32(ranks[2 * _WORDS + idx]), Int32(2)
        else:
            active = a & ~b
    base = bases[part * _WARPS + idx // _PER_WARP]
    pos = base + rank + Int32(cute.arch.popc(active & (bit - 1)))
    offset = masks.layout((Int64(block) * halves + half, pos % width))
    old = cute.arch.atomic_or(
        masks.iterator + offset,
        masks.element_type(1) << (owner % 64),
        sem="relaxed",
        scope="cta",
    )
    # Only the first writer in the elected half publishes the shared start.
    if old == 0 and elected:
        starts[Int64(block), pos] = start


@cute.jit
def _visit(
    Routes: cute.Tensor,
    output: Output,
    table: Table,
    page: Int32,
    kv_tokens: Int32,
    count: Int32,
    group: Constexpr[int],
    emit: Constexpr[bool],
) -> None:
    # Indexer rows guarantee only the first count starts. Padding may contain valid IDs.
    tid, _, _ = cute.arch.thread_idx()
    _, _, block = output
    seen, _, _ = table
    capacity = Routes.shape[1] - 3
    size = group * capacity
    starts = cute.make_rmem_tensor(4, Int32)
    lengths = cute.make_rmem_tensor(4, Int32)
    for base in cl.range(0, size, 4 * _THREADS):
        for i in cl.range_constexpr(4):
            j = base + tid + i * _THREADS
            row = block * group + j // capacity
            src = Int64(min(row, Routes.shape[0] - 1))
            starts[i] = Routes[src, j % capacity]
            lengths[i] = Routes[src, capacity]
        for i in cl.range_constexpr(4):
            j = base + tid + i * _THREADS
            owner = j // capacity
            row = block * group + owner
            start = starts[i]
            page_id = cl.Uint32(start) >> _PAGE_BITS
            if (
                (j < size)
                & (row < Routes.shape[0])
                & (j % capacity < lengths[i])
                & (cl.Uint32(start) < cl.Uint32(kv_tokens))
                & (page_id == cl.Uint32(page))
            ):
                if cl.const_expr(emit):
                    _scatter(
                        output, table, count, owner, start, 2 if group == 128 else 1
                    )
                else:
                    idx = (owner // 64) * _WORDS + ((start >> 5) & (_WORDS - 1))
                    cute.arch.atomic_or(
                        seen.iterator + idx,
                        Int32(1) << (start & 31),
                        sem="relaxed",
                        scope="cta",
                    )


@cute.kernel
def merge_pages(  # noqa: PLR0912, PLR0915
    Routes: cute.Tensor,
    Starts: cute.Tensor,
    Masks: cute.Tensor,
    Counts: cute.Tensor,
    kv_tokens: Int32,
    group: Constexpr[int],
) -> None:
    tid, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    lane, warp = tid % 32, tid // 32
    halves: Constexpr[int] = 2 if group == 128 else 1
    parts: Constexpr[int] = 3 if group == 128 else 1
    # One bitmap per half. For a pair we rank left-only, shared and
    # right-only starts separately, then add the ranks if the union fits.
    sm = SmemAllocator()
    seen = sm.allocate_tensor(Int32, cute.make_layout(halves * _WORDS))
    # Ranks are local to a warp (at most 8192 starts), even for a full page.
    ranks = sm.allocate_tensor(cl.Int16, cute.make_layout(parts * _WORDS))
    totals = sm.allocate_tensor(Int32, cute.make_layout(parts * _WARPS))
    bases = sm.allocate_tensor(Int32, cute.make_layout(parts * _WARPS))
    table = seen, ranks, bases

    # Paired tiles need global part sizes before emitting page zero. Count
    # the other pages on the way down, then emit all pages in ascending order.
    pages = ((kv_tokens - 1) >> _PAGE_BITS) + 1
    extra = pages - 1 if cl.const_expr(group == 128) else Int32(0)
    stride, _, _ = cute.arch.grid_dim()
    for block in cl.range(cta, Counts.shape[0], stride):
        output = Starts, Masks, block
        offsets = cute.make_rmem_tensor(parts, Int32)
        offsets.fill(0)
        count = Int32(0)
        for step in cl.range(pages + extra):
            page = abs(step - extra)
            for i in cl.range_constexpr(halves * _WORDS // _THREADS):
                seen[i * _THREADS + tid] = 0
            cute.arch.sync_threads()
            _visit(Routes, output, table, page, kv_tokens, count, group, False)
            cute.arch.sync_threads()
            prefix, sizes = _rank(seen, ranks, totals, parts)

            # Clear both circular windows once, or just this page for forward.
            first, end = Int32(0), Int32(0)
            if cl.const_expr(group == 128):
                if step == extra:
                    left_end = offsets[0] + sizes[0]
                    shared_end = left_end + offsets[1] + sizes[1]
                    count = shared_end + offsets[2] + sizes[2]
                    end = min(count, Masks.shape[1])
                    offsets.fill(0)
                    if count > Masks.shape[1]:
                        offsets[1], offsets[2] = left_end, shared_end
            else:
                first = count
                count += sizes[0]
                end = count

            for part in cl.range_constexpr(parts):
                prefix[part] += offsets[part]
                offsets[part] += sizes[part]
            if step >= extra:
                if lane == 0:
                    if cl.const_expr(group == 128):
                        if count <= Masks.shape[1]:
                            prefix[0] += prefix[1] + prefix[2]
                    for part in cl.range_constexpr(parts):
                        bases[part * _WARPS + warp] = prefix[part]
                for i in cl.range(first + tid, end, _THREADS):
                    for half in cl.range_constexpr(halves):
                        Masks[Int64(block) * halves + half, i] = Masks.element_type(0)
                cute.arch.sync_threads()
                _visit(Routes, output, table, page, kv_tokens, count, group, True)
            cute.arch.sync_threads()
        if tid == 0:
            Counts[block] = count
