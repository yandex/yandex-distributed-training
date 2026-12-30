# mypy: disable-error-code="attr-defined,index,operator"
# ruff: noqa: N803, PLR2004

import cutlass as cl
from cutlass import Int32, cute
from cutlass.base_dsl.typing import Constexpr
from cutlass.memory import SmemAllocator


@cute.kernel
def compact_routes(
    Routes: cute.Tensor,
    Starts: cute.Tensor,
    Masks: cute.Tensor,
    Counts: cute.Tensor,
    group: Constexpr[int],
    span: Constexpr[int],
) -> None:
    """Merge group starts in shared memory for the D256 GQA path.

    A document may begin at an odd token. Keep both possible starts in
    each 32-bit word so the compaction can recover the exact position::

        word index      bits 31..16      bits 15..0
             2          mask for 5       mask for 4
             3          mask for 7       mask for 6
    """
    tid, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    warp, lane = tid // 32, tid % 32

    sm = SmemAllocator()
    masks = sm.allocate_tensor(Int32, cute.make_layout(span // 2))
    offsets = sm.allocate_tensor(Int32, cute.make_layout(32))
    width: Constexpr[int] = span // 2048
    for i in cl.range_constexpr(width):
        masks[tid + 1024 * i] = 0
    cute.arch.sync_threads()

    for i in cl.range_constexpr((group + 1) // 2):
        owner = 2 * i + tid // 512
        row = block * group + owner
        slot = tid % 512
        if (group % 2 == 0 or owner < group) and row < Routes.shape[0]:
            if slot < Routes[row, 512]:
                start = Routes[row, slot]
                if start >= 0 and start < span:
                    bit = Int32(1) << (owner + 16 * (start & 1))
                    cute.arch.atomic_or(
                        masks.iterator + (start >> 1), bit, sem="relaxed", scope="cta"
                    )
    cute.arch.sync_threads()

    # Each warp owns a disjoint interval of KV positions, in ascending order.
    first = warp * width * 32 + lane
    count = Int32(0)
    for i in cl.range(width, unroll=4):
        word = masks[first + 32 * i]
        count += Int32((word & 65535) != 0) + Int32((word >> 16) != 0)
    count = cute.arch.warp_redux_sync(count, "add")
    if lane == 0:
        offsets[warp] = count
    cute.arch.sync_threads()

    # Each warp reduces the counts of its predecessors without a second block barrier.
    dest = cute.arch.warp_redux_sync(offsets[lane] * Int32(lane < warp), "add")
    if tid == 1023:
        Counts[block] = dest + count

    for i in cl.range(width, unroll=4):
        idx = first + i * 32
        word = masks[idx]
        lo, hi = word & 65535, (word >> 16) & 65535
        a, b = cute.arch.vote_ballot_sync(lo != 0), cute.arch.vote_ballot_sync(hi != 0)
        left_mask = cute.arch.lanemask_lt()
        pos = dest + cute.arch.popc(a & left_mask) + cute.arch.popc(b & left_mask)

        if lo != 0:
            Starts[block, pos], Masks[block, pos] = 2 * idx, lo
            pos += 1
        if hi != 0:
            Starts[block, pos], Masks[block, pos] = 2 * idx + 1, hi
        dest += cute.arch.popc(a) + cute.arch.popc(b)
