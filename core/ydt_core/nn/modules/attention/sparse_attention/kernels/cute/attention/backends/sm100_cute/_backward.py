# mypy: disable-error-code="assignment,attr-defined,import-untyped,index,operator"
# CuTe specializes tensor ranks and scalar types that its Python annotations leave as unions.

# ruff: noqa: N803, PLR0912, PLR0915, PLR2004

import cuda.bindings.driver as cuda
import cutlass as cl
from cutlass import BFloat16, Float32, Int32, cute
from cutlass.base_dsl.typing import Constexpr
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cute.typing import Pointer
from cutlass.memory import SmemAllocator

from .._merge import launch_merge  # noqa: TID252
from .._tiles import (  # noqa: TID252
    attention_grid,
    load_queries,
    query_coords,
    shared_tile,
    transpose,
)
from ._common import (
    accumulate_product,
    allocate_tmem,
    finish_read,
    issue_product,
    layout,
    load_routes,
    prefetch_kv,
    product,
    read_kv_grad,
    read_product,
    route,
    scatter_kv_grad,
    store_row,
    tiled_mma,
    wait_product,
)


@cute.jit
def restore_probabilities(
    scores: cute.Tensor,
    members: cute.Tensor,
    member_bit: cl.Numeric,
    valid_row: cl.Boolean,
    scale: Constexpr[float],
    lse: Float32,
) -> None:
    for j in cl.range(64, unroll_full=True):
        p = Float32(0)
        if valid_row and (members[j] & member_bit) != 0:
            p = cute.math.exp(scores[j] * scale - lse, fastmath=True)
        scores[j] = p


@cute.jit
def score_gradient(
    dp: cute.Tensor,
    probabilities: cute.Tensor,
    delta: Float32,
    scale: Constexpr[float],
    selected: Int32,
) -> cute.Tensor:
    values: cute.Tensor = cute.make_rmem_tensor(64, BFloat16)
    for j in cl.range(64, unroll_full=True):
        ds = Float32(0)
        # A singleton softmax is constant even if dP and delta rounded differently.
        if selected > 1:
            ds = (dp[j] - delta) * probabilities[j] * scale
        values[j] = BFloat16(ds)
    return values


@cute.jit
def scatter_pair(
    values: cute.Tensor,
    out: cute.Tensor,
    positions: cute.Tensor,
    members: cute.Tensor,
    kv_head: cl.Int32,
    row: cl.Int32,
    columns: Constexpr[int],
    int64_index_cast: Constexpr[bool],
) -> None:
    index_dtype = cl.Int64 if int64_index_cast else cl.Int32
    pair = cute.make_rmem_tensor(2, Float32)

    if row < 64:
        if members[row] != 0:
            pos = index_dtype(positions[row])
            for i in cl.range_constexpr(columns // 2):
                pair[0] = values[2 * i]
                pair[1] = values[2 * i + 1]
                cute.arch.atomic_add(
                    out.iterator + out.layout((pos, kv_head, 2 * i)),
                    pair.load().ir_value(),
                    sem="relaxed",
                    scope="gpu",
                )


@cute.jit
def meet(barrier: Pointer, slot: Int32) -> None:
    cute.arch.mbarrier_arrive(barrier)
    cute.arch.mbarrier_wait(barrier, slot)


class Backward:
    def __init__(
        self, dim: int, ratio: int, group: int, heads: int, *, span: int = 0
    ) -> None:
        self.span = span
        self.dim, self.ratio, self.queries, self.heads = dim, ratio, group, heads
        self.pipelined = dim in (128, 256)
        self.specialized = group == 128
        self.parts = 2 if self.pipelined else 1
        self.threads = 128 * self.parts

    @cute.jit
    def __call__(
        self,
        Q: cute.Tensor,
        K: cute.Tensor,
        V: cute.Tensor,
        DO: cute.Tensor,
        LSE: cute.Tensor,
        Delta: cute.Tensor,
        Routes: cute.Tensor,
        Starts: cute.Tensor,
        Masks: cute.Tensor,
        Counts: cute.Tensor,
        DQ: cute.Tensor,
        DK: cute.Tensor,
        DV: cute.Tensor,
        scale: Constexpr[float],
        int64_index_cast: Constexpr[bool],
        stream: cuda.CUstream,
    ) -> None:
        launch_merge(
            (Routes, Starts, Masks, Counts),
            K.shape[0],
            self.queries,
            stream,
            span=self.span,
        )

        qk = tiled_mma(64)
        dq = tiled_mma(self.dim, b_major=OperandMajorMode.MN)
        dkv = tiled_mma(
            self.dim,
            a_major=OperandMajorMode.MN,
            b_major=OperandMajorMode.MN,
            rows=64 if self.pipelined else 128,
        )

        self.kernel(
            Q,
            K,
            V,
            DO,
            LSE,
            Delta,
            Routes,
            Starts,
            Masks,
            Counts,
            DQ,
            DK,
            DV,
            scale,
            int64_index_cast,
            qk,
            dq,
            dkv,
            layout(128, self.dim),
            layout(64, self.dim),
            layout(128, 64 if self.pipelined else 128),
        ).launch(
            grid=attention_grid(Q, K, self.queries, self.heads),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        Q: cute.Tensor,
        K: cute.Tensor,
        V: cute.Tensor,
        DO: cute.Tensor,
        LSE: cute.Tensor,
        Delta: cute.Tensor,
        Routes: cute.Tensor,
        Starts: cute.Tensor,
        Masks: cute.Tensor,
        Counts: cute.Tensor,
        DQ: cute.Tensor,
        DK: cute.Tensor,
        DV: cute.Tensor,
        scale: Constexpr[float],
        int64_index_cast: Constexpr[bool],
        qk: cute.TiledMma,
        dq: cute.TiledMma,
        dkv: cute.TiledMma,
        q_layout: cute.ComposedLayout,
        kv_layout: cute.ComposedLayout,
        p_layout: cute.ComposedLayout,
    ) -> None:
        """Reconstruct probabilities from Q, K and the saved log-sum-exp.

        Each block owns its dQ rows. Multiple slots and blocks can contribute
        to the same K/V token. For token 8 in the ``_pack_rows`` example::

            q0 tail,  mask 01  ----+
                                   +--> atomic adds to dK[8] and dV[8]
            q1 group, mask 10  ----+

        Keep the current positions and masks until both scatters finish,
        even when the next tile has already started loading.
        """
        tid, _, _ = cute.arch.thread_idx()
        group, kv_head, _ = cute.arch.block_idx()

        sm = SmemAllocator()
        sq = shared_tile(sm, q_layout)
        sdo = shared_tile(sm, q_layout)
        sk = shared_tile(sm, kv_layout)
        sv = shared_tile(sm, kv_layout)
        sp = shared_tile(sm, p_layout)
        short_p = cute.local_tile(sp, (128, 64), (0, 0))

        # dK and dV reduce over query rows. A 64-query MHA group fills half of the QK tile.
        if cl.const_expr(
            (self.dim == 128 and self.queries * self.heads <= 64) or self.queries == 64
        ):
            kv_p = cute.local_tile(sp, (64, 64), (0, 0))
            kv_q = cute.local_tile(sq, (64, self.dim), (0, 0))
            kv_do = cute.local_tile(sdo, (64, self.dim), (0, 0))
        else:
            kv_p, kv_q, kv_do = sp, sq, sdo

        # The current tile's scatter overlaps the next tile's gather.
        slots = cute.make_layout((64, 2))
        position_buffers = sm.allocate_tensor(Int32, slots)
        mask_slots = cute.make_layout((128 if self.specialized else 64, 2))
        member_buffers = sm.allocate_tensor(Masks.element_type, mask_slots)
        columns = 2 * self.dim if self.pipelined else max(64, self.dim)
        if cl.const_expr(self.specialized):
            probs = shared_tile(sm, p_layout)
        # Four MMA completion signals, three handoffs between warp groups,
        # and a final rendezvous within the scatter group.
        arrivals = (1, 1, 1, 1, 256, 256, 256, 128) if self.specialized else (1,)
        tmem, ptr, barrier = allocate_tmem(sm, columns, self.threads, arrivals)

        lane_row = tid % 128
        member_bit = Masks.element_type(1) << (
            (lane_row // self.heads) % Masks.element_type.width
        )
        gqa = Q.shape[1] // K.shape[1]
        row, head, valid_row = query_coords(
            lane_row, Q.shape[0], gqa, self.queries, self.heads
        )

        saved_lse, delta = Float32(0), Float32(0)
        selected_count = Int32(0)
        if valid_row:
            selected_count = (
                Routes[row, Routes.shape[1] - 3] * self.ratio
                + Routes[row, Routes.shape[1] - 1]
            )
            saved_lse, delta = LSE[row, head], Delta[row, head]

        load_queries(
            ((Q, sq), (DO, sdo)),
            gqa,
            self.queries,
            self.heads,
            128,
            self.threads,
            int64_index_cast,
        )
        if cl.const_expr(not self.pipelined):
            for j in cl.range(64, 128, unroll_full=True):
                sp[tid, j] = BFloat16(0)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)

        gradq = cute.make_rmem_tensor(self.dim // self.parts, Float32)
        gradq.fill(0)

        # Five products per tile (QK, dP, dQ, dK, dV) flip the start phase each iteration.
        phase = Int32(0)
        count = Counts[group]
        selection = Routes, Starts, Masks, count
        total = self.queries * (self.ratio - 1) + count * self.ratio

        if total > 0:
            positions, members = position_buffers[None, 0], member_buffers[None, 0]
            load_routes(selection, 0, positions, members, self.ratio, self.queries)
            prefetch_kv(
                K, V, positions, members, sk, sv, self.threads, int64_index_cast
            )

        if cl.const_expr(self.specialized):
            # Separate loops keep the dK/dV registers out of the softmax warp group.
            # Both groups prefetch the next K/V tile once dQ has finished reading K.
            qk_done, dp_done, dq_done = barrier + 1, barrier + 2, barrier + 3
            ready, published, consumed = barrier + 4, barrier + 5, barrier + 6
            i64: Constexpr[bool] = int64_index_cast
            if tid < 128:
                for begin in cl.range(0, total, 64):
                    slot = (begin // 64) % 2
                    members = cute.local_tile(
                        member_buffers, (64, 1), (tid // 64, slot)
                    )
                    next_kv = position_buffers[None, slot ^ 1]
                    next_mask = member_buffers[None, slot ^ 1]
                    cute.arch.cp_async_wait_group(0)
                    meet(ready, slot)

                    issue_product(qk, sq, sk, ptr, qk_done, 64, False, sync=False)
                    issue_product(qk, sdo, sv, ptr + 64, dp_done, 64, False, sync=False)
                    wait_product(qk_done, slot)
                    probabilities = read_product(ptr, 64, warp_group=True)
                    restore_probabilities(
                        probabilities, members, member_bit, valid_row, scale, saved_lse
                    )
                    wait_product(dp_done, slot)
                    dp = read_product(ptr + 64, 64, warp_group=True)
                    finish_read()

                    ds = score_gradient(dp, probabilities, delta, scale, selected_count)
                    store_row(ds, sp, tid, 64)
                    rounded = cute.make_rmem_tensor(64, BFloat16)
                    rounded.store(probabilities.load().to(BFloat16))
                    store_row(rounded, probs, tid, 64)
                    meet(published, slot)

                    issue_product(
                        dq,
                        sp,
                        transpose(sk),
                        ptr + self.dim,
                        dq_done,
                        self.dim,
                        begin != 0,
                        sync=False,
                    )
                    self._issue_dkv(dkv, sp, sq, ptr, barrier)
                    wait_product(dq_done, slot)
                    if begin + 64 < total:
                        prefetch_kv(K, V, next_kv, next_mask, sk, sv, self.threads, i64)

                    # dV can overwrite dK in TMEM once the scatter group has read it.
                    meet(consumed, slot)
                    self._issue_dkv(dkv, probs, sdo, ptr, barrier)
            else:
                if total > 0:
                    cute.arch.cp_async_wait_group(0)
                    meet(ready, 0)
                for begin in cl.range(0, total, 64):
                    slot = (begin // 64) % 2
                    pos = position_buffers[None, slot]
                    members = member_buffers[None, slot]
                    next_kv = position_buffers[None, slot ^ 1]
                    next_mask = member_buffers[None, slot ^ 1]
                    if (tid < 192) and (begin + 64 < total):
                        route(
                            tid - 128,
                            begin + 64,
                            next_kv,
                            next_mask,
                            selection,
                            self.ratio,
                            self.queries,
                        )
                    meet(published, slot)
                    wait_product(dq_done, slot)
                    if begin + 64 < total:
                        prefetch_kv(K, V, next_kv, next_mask, sk, sv, self.threads, i64)

                    wait_product(barrier, 0)
                    dk = read_kv_grad(dkv, ptr, self.dim, parts=1)
                    meet(consumed, slot)
                    scatter_kv_grad(dk, DK, pos, members, kv_head, i64)

                    wait_product(barrier, 1)
                    dv = read_kv_grad(dkv, ptr, self.dim, parts=1)
                    if begin + 64 < total:
                        cute.arch.cp_async_wait_group(0)
                        meet(ready, slot ^ 1)
                    scatter_kv_grad(dv, DV, pos, members, kv_head, i64)
                    # Finish reading this slot before writing routes two tiles ahead.
                    meet(barrier + 7, slot)

            cute.arch.sync_threads()
            self._store_dq(DQ, gradq, row, head, valid_row, ptr, total, i64)
            cute.arch.sync_threads()
            tmem.free(ptr)
            return

        for begin in cl.range(0, total, 64):
            slot = (begin // 64) % 2
            positions, members = (
                position_buffers[None, slot],
                member_buffers[None, slot],
            )
            next_positions = position_buffers[None, slot ^ 1]
            next_members = member_buffers[None, slot ^ 1]
            cute.arch.cp_async_wait_group(0)

            if cl.const_expr(self.pipelined):
                # Later QK products were issued before the preceding dV scatter.
                if begin == 0:
                    issue_product(qk, sq, sk, ptr, barrier, 64, False)
                wait_product(barrier, phase)
                probabilities = read_product(ptr, 64)
            else:
                probabilities = product(qk, sq, sk, ptr, barrier, phase, 64)
            phase ^= 1

            # dP reuses TMEM while the other warps compute exponentials.
            issue_product(qk, sdo, sv, ptr, barrier, 64, False)

            if tid < 128:
                restore_probabilities(
                    probabilities, members, member_bit, valid_row, scale, saved_lse
                )
            elif cl.const_expr(self.pipelined):
                if (tid < 192) and (begin + 64 < total):
                    route(
                        tid - 128,
                        begin + 64,
                        next_positions,
                        next_members,
                        selection,
                        self.ratio,
                        self.queries,
                    )

            wait_product(barrier, phase)
            dp = read_product(ptr, 64)
            phase ^= 1

            rounded_probabilities = cute.make_rmem_tensor(64, BFloat16)
            if tid < 128:
                ds_values = score_gradient(
                    dp, probabilities, delta, scale, selected_count
                )
                store_row(ds_values, sp, tid, 64)
                rounded_probabilities.store(probabilities.load().to(BFloat16))

            if cl.const_expr(self.pipelined):
                accumulate_product(
                    dq,
                    short_p,
                    transpose(sk),
                    ptr + self.dim,
                    barrier,
                    phase,
                    self.dim,
                    begin != 0,
                )
            else:
                local_dq = product(
                    dq, short_p, transpose(sk), ptr, barrier, phase, self.dim
                )
                gradq.store(gradq.load() + local_dq.load())
            phase ^= 1

            if cl.const_expr(self.pipelined):
                # The issue barrier lets every warp observe dQ completion before phase reuse.
                self._issue_dkv(dkv, kv_p, kv_q, ptr, barrier)

            # dQ is the last reader of K. Its issue barrier has published
            # the next tile's positions if we computed them during dP.
            if begin + 64 < total:
                if cl.const_expr(not self.pipelined):
                    load_routes(
                        selection,
                        begin + 64,
                        next_positions,
                        next_members,
                        self.ratio,
                        self.queries,
                    )
                prefetch_kv(
                    K,
                    V,
                    next_positions,
                    next_members,
                    sk,
                    sv,
                    self.threads,
                    int64_index_cast,
                )

            if cl.const_expr(self.pipelined):
                wait_product(barrier, phase)
                local_dk = read_kv_grad(dkv, ptr, self.dim)
            else:
                local_dk = product(
                    dkv,
                    transpose(kv_p),
                    transpose(kv_q),
                    ptr,
                    barrier,
                    phase,
                    self.dim,
                )

                scatter_pair(
                    local_dk,
                    DK,
                    positions,
                    members,
                    kv_head,
                    lane_row,
                    self.dim,
                    int64_index_cast,
                )
            phase ^= 1

            # dK consumed dS. Reuse its shared tile for the probabilities needed by dV.
            if tid < 128:
                store_row(rounded_probabilities, sp, tid, 64)

            if cl.const_expr(self.pipelined):
                # dK is in registers, so dV can reuse TMEM during the dK scatter.
                self._issue_dkv(dkv, kv_p, kv_do, ptr, barrier)

                scatter_kv_grad(
                    local_dk, DK, positions, members, kv_head, int64_index_cast
                )

                wait_product(barrier, phase)
                local_dv = read_kv_grad(dkv, ptr, self.dim)

                if begin + 64 < total:
                    # dV is drained; only the next tile's K readiness remains.
                    cute.arch.cp_async_wait_group(0)
                    issue_product(qk, sq, sk, ptr, barrier, 64, False)

                scatter_kv_grad(
                    local_dv, DV, positions, members, kv_head, int64_index_cast
                )
            else:
                local_dv = product(
                    dkv,
                    transpose(kv_p),
                    transpose(kv_do),
                    ptr,
                    barrier,
                    phase,
                    self.dim,
                )

                scatter_pair(
                    local_dv,
                    DV,
                    positions,
                    members,
                    kv_head,
                    lane_row,
                    self.dim,
                    int64_index_cast,
                )
            phase ^= 1

            if cl.const_expr(not self.pipelined):
                cute.arch.sync_threads()

        self._store_dq(DQ, gradq, row, head, valid_row, ptr, total, int64_index_cast)
        cute.arch.sync_threads()
        tmem.free(ptr)

    @cute.jit
    def _issue_dkv(
        self,
        mma: cute.TiledMma,
        weights: cute.Tensor,
        rows: cute.Tensor,
        ptr: Pointer,
        barrier: Pointer,
    ) -> None:
        issue_product(
            mma,
            transpose(weights),
            transpose(rows),
            ptr,
            barrier,
            self.dim,
            False,
            rows=64,
            sync=not self.specialized,
        )

    @cute.jit
    def _store_dq(
        self,
        DQ: cute.Tensor,
        gradq: cute.Tensor,
        row: Int32,
        head: Int32,
        valid_row: cl.Boolean,
        ptr: Pointer,
        total: Int32,
        int64_index_cast: Constexpr[bool],
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        index_dtype = cl.Int64 if int64_index_cast else cl.Int32
        if cl.const_expr(self.pipelined):
            if total > 0:
                result = read_product(ptr + self.dim, self.dim, self.parts)
                gradq.store(result.load())

        if valid_row:
            dq_row = index_dtype(row)
            if cl.const_expr(self.pipelined):
                values = cute.make_rmem_tensor(self.dim // self.parts, BFloat16)
                values.store(gradq.load().to(BFloat16))
                feature_base = (tid // 128) * (self.dim // self.parts)
                start = cute.assume(DQ.layout((dq_row, head, feature_base)), divby=8)
                out = cute.make_tensor(
                    DQ.iterator + start, cute.make_layout(self.dim // self.parts)
                )
                cute.autovec_copy(values, out)
            else:
                for d in cl.range(self.dim, unroll_full=True):
                    DQ[dq_row, head, d] = BFloat16(gradq[d])
