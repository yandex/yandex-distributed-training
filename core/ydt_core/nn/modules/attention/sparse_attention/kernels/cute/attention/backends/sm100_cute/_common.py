# mypy: disable-error-code="assignment,attr-defined,index,no-any-return,operator,union-attr"
# CuTe specializes tensor ranks and scalar types that its Python annotations leave as unions.
# ruff: noqa: N803, PLR2004

import cutlass as cl
from cutlass import BFloat16, Float32, Int32, cute
from cutlass.base_dsl.typing import Constexpr
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cute.nvgpu import tcgen05 as tc
from cutlass.cute.typing import Pointer, Shape
from cutlass.experimental.primitives.nvvm_wrapper import tcgen05_fence
from cutlass.memory import SmemAllocator, TmemAllocator
from cutlass.pipeline import NamedBarrier

from .._tiles import copy_eight  # noqa: TID252

Selection = tuple[cute.Tensor, cute.Tensor, cute.Tensor, Int32]
KVFragment = tuple[cute.Tensor, cute.Tensor, Shape, Int32]


@cute.jit
def tiled_mma(
    n: Constexpr[int],
    a_major: Constexpr[OperandMajorMode] = OperandMajorMode.K,
    b_major: Constexpr[OperandMajorMode] = OperandMajorMode.K,
    rows: Constexpr[int] = 128,
) -> cute.TiledMma:
    return cute.make_tiled_mma(
        tc.MmaF16BF16Op(
            BFloat16,
            Float32,
            (rows, n, 16),
            tc.CtaGroup.ONE,
            tc.OperandSource.SMEM,
            a_major,
            b_major,
        )
    )


@cute.jit
def layout(rows: Constexpr[int], columns: Constexpr[int]) -> cute.ComposedLayout:
    kind = (
        tc.SmemLayoutAtomKind.K_SW64 if columns == 32 else tc.SmemLayoutAtomKind.K_SW128
    )
    atom = tc.make_smem_layout_atom(kind, BFloat16)
    return cute.tile_to_shape(atom, (rows, columns), order=(1, 0))


@cute.jit
def allocate_tmem(
    sm: SmemAllocator,
    columns: Constexpr[int],
    threads: Constexpr[int],
    arrivals: Constexpr[tuple[int, ...]] = (1,),
) -> tuple[TmemAllocator, Pointer, Pointer]:
    tid, _, _ = cute.arch.thread_idx()
    barrier = sm.allocate_array(cl.Int64, len(arrivals))
    holder = sm.allocate_array(Int32, 1)
    if tid == 0:
        for i in cl.range_constexpr(len(arrivals)):
            cute.arch.mbarrier_init(barrier + i, arrivals[i])
    cute.arch.mbarrier_init_fence()

    tmem = TmemAllocator(
        holder, barrier_for_retrieve=NamedBarrier(barrier_id=1, num_threads=threads)
    )
    tmem.allocate(columns)
    tmem.wait_for_alloc()
    ptr = tmem.retrieve_ptr(Float32)
    tmem.relinquish_alloc_permit()
    return tmem, ptr, barrier


@cute.jit
def route(
    lane: cl.Int32,
    begin: cl.Int32,
    positions: cute.Tensor,
    members: cute.Tensor,
    selection: Selection,
    ratio: Constexpr[int],
    queries: Constexpr[int],
) -> None:
    """Map a tile slot to an absolute K/V position and a query mask.

    Reserve ``ratio - 1`` tail slots per query, then expand the merged groups.
    For two queries with ``ratio=4``, a dot marks a slot with a zero mask::

        source      q0 tail  | q1 tail |  full groups
        positions    8  9 10 | .  .  . | 0..3  4..7  8..11
        mask        01 01 01 | .  .  . |   01    11     10

    The two occurrences of position 8 belong to different queries.
    """
    group, _, _ = cute.arch.block_idx()
    routes, starts, masks, count = selection
    tail: Constexpr[int] = queries * (ratio - 1)
    topk = routes.shape[1] - 3
    pos = Int32(0)
    bits = masks.element_type(0)
    high = masks.element_type(0)
    slot = begin + lane

    if slot < tail:
        owner = slot // max(1, ratio - 1)
        row = group * queries + owner
        if row < routes.shape[0]:
            offset = slot % max(1, ratio - 1)
            if offset < routes[row, topk + 2]:
                pos = routes[row, topk + 1] + offset
                bits = masks.element_type(1) << (owner % masks.element_type.width)
                if cl.const_expr(queries == 128):
                    if owner >= 64:
                        high = bits
                        bits = masks.element_type(0)
    else:
        index = (slot - tail) // ratio
        if index < count:
            pos = starts[group, index] + (slot - tail) % ratio
            if cl.const_expr(queries == 128):
                # Each half owns a window of 64 * K starts. The second
                # window wraps when the union exceeds one row of masks.
                width = masks.shape[1]
                if index < width:
                    bits = masks[2 * group, index]
                if index >= count - width:
                    high = masks[2 * group + 1, index % width]
            else:
                bits = masks[group, index]

    positions[lane] = pos
    members[lane] = bits
    if cl.const_expr(queries == 128):
        members[64 + lane] = high


@cute.jit
def product(
    mma: cute.TiledMma,
    a: cute.Tensor,
    b: cute.Tensor,
    ptr: Pointer,
    barrier: Pointer,
    phase: cl.Int32,
    n: Constexpr[int],
    parts: Constexpr[int] = 1,
    rows: Constexpr[int] = 128,
) -> cute.Tensor:
    accumulate_product(mma, a, b, ptr, barrier, phase, n, False, rows)
    if cl.const_expr(rows == 128):
        return read_product(ptr, n, parts)

    tid, _, _ = cute.arch.thread_idx()
    acc = cute.make_tensor(
        ptr, mma.make_fragment_C(mma.partition_shape_C((64, n))).layout
    )
    cp = tc.make_tmem_copy(
        cute.make_copy_atom(tc.Ld16x64bOp(tc.Repetition.x8), Float32), acc
    )

    thread = cp.get_slice(tid)
    source = thread.partition_S(acc)
    coordinates = thread.partition_D(
        mma.get_slice(0).partition_C(cute.make_identity_tensor((64, n)))
    )
    # TMEM's source layout includes packed bits, not the register element count.
    values = cute.make_rmem_tensor(coordinates.shape, Float32)

    cute.copy(cp, source, values)
    finish_read()
    return cute.make_tensor(values.iterator, cute.make_layout(n // 2))


@cute.jit
def accumulate_product(
    mma: cute.TiledMma,
    a: cute.Tensor,
    b: cute.Tensor,
    ptr: Pointer,
    barrier: Pointer,
    phase: cl.Int32,
    n: Constexpr[int],
    accumulate: cl.Boolean,
    rows: Constexpr[int] = 128,
    warp_group: Constexpr[bool] = False,
) -> None:
    issue_product(mma, a, b, ptr, barrier, n, accumulate, rows, sync=not warp_group)
    wait_product(barrier, phase)


@cute.jit
def wait_product(barrier: Pointer, phase: cl.Int32) -> None:
    cute.arch.mbarrier_wait(barrier, phase)
    tcgen05_fence("after_thread_sync")


@cute.jit
def finish_read() -> None:
    # A CTA barrier alone does not drain asynchronous tcgen05.ld instructions.
    cute.arch.fence_view_async_tmem_load()
    tcgen05_fence("before_thread_sync")


@cute.jit
def read_product(
    ptr: Pointer,
    n: Constexpr[int],
    parts: Constexpr[int] = 1,
    warp_group: Constexpr[bool] = False,
) -> cute.Tensor:
    tid, _, _ = cute.arch.thread_idx()
    columns: Constexpr[int] = n // parts
    read_acc = cute.make_tensor(
        ptr + (tid // 128) * columns if cl.const_expr(parts > 1) else ptr,
        cute.make_layout(((128, columns), 1, 1), stride=((65536, 1), 0, 0)),
    )

    cp = tc.make_tmem_copy(
        cute.make_copy_atom(
            tc.Ld32x32bOp(
                tc.Repetition.x32 if cl.const_expr(warp_group) else tc.Repetition.x8
            ),
            Float32,
        ),
        read_acc,
    )

    thread = cp.get_slice(tid % 128)
    source = thread.partition_S(read_acc)
    coordinates = thread.partition_D(cute.make_identity_tensor(((128, columns), 1, 1)))
    # TMEM's source layout includes packed bits, not the register element count.
    values = cute.make_rmem_tensor(coordinates.shape, Float32)

    cute.copy(cp, source, values)
    if cl.const_expr(not warp_group):
        finish_read()
    return cute.make_tensor(values.iterator, cute.make_layout(columns))


@cute.jit
def load_routes(
    selection: Selection,
    begin: cl.Int32,
    positions: cute.Tensor,
    members: cute.Tensor,
    ratio: Constexpr[int],
    queries: Constexpr[int],
) -> None:
    tid, _, _ = cute.arch.thread_idx()
    if tid < 64:
        route(tid, begin, positions, members, selection, ratio, queries)
    cute.arch.sync_threads()


@cute.jit
def active(members: cute.Tensor, token: cl.Int32) -> cl.Boolean:
    bits = members[token]
    if cl.const_expr(cute.size(members) == 128):
        bits = bits | members[64 + token]
    return cl.Boolean(bits != 0)


@cute.jit
def prefetch_kv(
    K: cute.Tensor,
    V: cute.Tensor,
    positions: cute.Tensor,
    members: cute.Tensor,
    sk: cute.Tensor,
    sv: cute.Tensor,
    threads: Constexpr[int],
    int64_index_cast: Constexpr[bool],
) -> None:
    # Callers publish positions/members with a CTA barrier before entering this helper.
    tid, _, _ = cute.arch.thread_idx()
    _, kv_head, _ = cute.arch.block_idx()
    dim = K.shape[2]

    for item in cl.range_constexpr(64 * dim // (threads * 8)):
        offset = (item * threads + tid) * 8
        token, feature = offset // dim, offset % dim
        pos, valid = positions[token], active(members, token)
        copy_eight(K, sk, pos, kv_head, token, feature, valid, int64_index_cast)
        copy_eight(V, sv, pos, kv_head, token, feature, valid, int64_index_cast)
    cute.arch.cp_async_commit_group()


@cute.jit
def read_kv_grad(
    mma: cute.TiledMma, ptr: Pointer, n: Constexpr[int], parts: Constexpr[int] = 2
) -> KVFragment:
    tid, _, _ = cute.arch.thread_idx()
    columns: Constexpr[int] = n // parts
    base = (tid // 128 % parts) * columns
    full = mma.make_fragment_C(mma.partition_shape_C((64, n)))
    shape = ((full.shape[0][0], columns), 1, 1)
    read_acc = cute.make_tensor(
        ptr + cute.assume(base, divby=2),
        cute.make_layout(shape, stride=full.stride),
    )

    cp = tc.make_tmem_copy(
        cute.make_copy_atom(tc.Ld16x256bOp(tc.Repetition.x1), Float32), read_acc
    )

    thread = cp.get_slice(tid % 128)
    source = thread.partition_S(read_acc)
    coords = thread.partition_D(cute.make_identity_tensor(shape))
    values = cute.make_rmem_tensor(coords.shape, Float32)

    cute.copy(cp, source, values)
    finish_read()

    # Keep the TMEM coordinates with the registers while the next MMA runs.
    return values, coords, full.shape[0][0], base


@cute.jit
def scatter_kv_grad(
    fragment: KVFragment,
    output: cute.Tensor,
    positions: cute.Tensor,
    members: cute.Tensor,
    kv_head: cl.Int32,
    int64_index_cast: Constexpr[bool],
) -> None:
    values, coords, row_shape, base = fragment
    index_dtype = cl.Int64 if int64_index_cast else cl.Int32

    # Four values become contiguous in the FP32 workspace by rotating feature bits 1:3.
    # The final cast restores feature order; MMA operands and TMEM keep their original layouts.
    quad = cute.make_rmem_tensor(4, Float32)
    for r in cl.range_constexpr(2):
        coord = coords[2 * r]
        row = cute.crd2idx(coord[0][0], row_shape)
        column = coord[0][1]

        if active(members, row):
            position = index_dtype(positions[row])
            target = output.iterator + output.layout(
                (position, kv_head, base + 2 * column)
            )

            for c in cl.range_constexpr(cute.size(values) // 8):
                quad[0] = values[2 * r + 8 * c]
                quad[1] = values[2 * r + 8 * c + 1]
                quad[2] = values[2 * r + 8 * c + 4]
                quad[3] = values[2 * r + 8 * c + 5]
                cute.arch.atomic_add(
                    target + 16 * c, quad.load().ir_value(), sem="relaxed", scope="gpu"
                )


@cute.jit
def store_row(
    source: cute.Tensor, dest: cute.Tensor, row: cl.Int32, columns: Constexpr[int]
) -> None:
    # Swizzling preserves contiguous eight-BF16 groups within each aligned row.
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128
    )

    for i in cl.range_constexpr(columns // 8):
        src = cute.make_tensor(source.iterator + 8 * i, cute.make_layout(8))
        dst = cute.make_tensor(
            dest.iterator + cute.assume(dest.layout((row, 8 * i)), divby=8),
            cute.make_layout(8),
        )
        cute.copy(atom, src, dst)


@cute.jit
def issue_product(
    mma: cute.TiledMma,
    a: cute.Tensor,
    b: cute.Tensor,
    ptr: Pointer,
    barrier: Pointer,
    n: Constexpr[int],
    accumulate: cl.Boolean,
    rows: Constexpr[int] = 128,
    sync: Constexpr[bool] = True,
) -> None:
    tid, _, _ = cute.arch.thread_idx()
    # One barrier orders both the last TMEM reads and the next SMEM operands.
    # Warp-specialized forward synchronizes its consumer warps in the caller.
    if cl.const_expr(sync):
        cute.arch.sync_threads()

    tcgen05_fence("after_thread_sync")
    cute.arch.fence_proxy("async.shared", space="cta")

    am = mma.make_fragment_A(mma.get_slice(0).partition_A(a))
    bm = mma.make_fragment_B(mma.get_slice(0).partition_B(b))
    acc = mma.make_fragment_C(mma.partition_shape_C((rows, n)))
    acc = cute.make_tensor(ptr, acc.layout)

    if tid // 32 == 0:
        mma.set(tc.Field.ACCUMULATE, accumulate)
        # Partial unrolling bounds the number of live operand descriptors.
        cute.gemm(mma, acc, am[None, None, 0], bm[None, None, 0], acc)
        mma.set(tc.Field.ACCUMULATE, True)
        for kk in cl.range(1, cute.size(am.shape[2]), unroll=4):  # type: ignore[call-overload]
            cute.gemm(mma, acc, am[None, None, kk], bm[None, None, kk], acc)

        with cute.arch.elect_one():
            tc.commit(barrier)
