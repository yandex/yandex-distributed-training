# mypy: disable-error-code="attr-defined,import-untyped,index,operator"
# CuTe specializes tensor ranks and scalar types that its Python annotations leave as unions.
# ruff: noqa: N803, PLR0912, PLR0915, PLR2004

import cuda.bindings.driver as cuda
import cutlass as cl
from cutlass import BFloat16, Float32, Int32, cute
from cutlass.base_dsl.typing import Constexpr
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cute.nvgpu import tcgen05 as tc
from cutlass.cute.typing import Coord
from cutlass.memory import SmemAllocator
from cutlass.pipeline import NamedBarrier

# Keep attention importable as a standalone package.
from .._merge import launch_merge  # noqa: TID252
from .._tiles import (  # noqa: TID252
    attention_grid,
    copy_eight,
    load_queries,
    query_coords,
    shared_tile,
    transpose,
)
from ._common import (
    Selection,
    accumulate_product,
    allocate_tmem,
    finish_read,
    layout,
    load_routes,
    prefetch_kv,
    product,
    read_product,
    store_row,
    tiled_mma,
)


@cute.jit
def store_output(
    Out: cute.Tensor,
    Y: cute.Tensor,
    coord: Coord,
    values: cute.Tensor,
    width: Constexpr[int],
) -> None:
    """Store BF16 output and, during training, the FP32 row used by backward."""
    idx = cute.assume(Out.layout(coord), divby=8)
    if cl.const_expr(Out.element_type == Float32):
        cute.autovec_copy(
            values, cute.make_tensor(Out.iterator + idx, cute.make_layout(width))
        )

    public = cute.make_rmem_tensor(width, BFloat16)
    public.store(values.load().to(BFloat16))
    cute.autovec_copy(
        public, cute.make_tensor(Y.iterator + idx, cute.make_layout(width))
    )


class Forward:
    def __init__(
        self, dim: int, ratio: int, group: int, heads: int, *, span: int = 0
    ) -> None:
        self.span = span
        self.dim, self.ratio, self.queries, self.heads = dim, ratio, group, heads
        self.kv_rows = 128 if span else 64
        self.threads = 256 if span else 128
        self.rows = 64 if dim in (128, 256) and group * heads <= 64 else 128
        self.parts = 128 // self.rows

    @cute.jit
    def __call__(
        self,
        Q: cute.Tensor,
        K: cute.Tensor,
        V: cute.Tensor,
        Routes: cute.Tensor,
        Starts: cute.Tensor,
        Masks: cute.Tensor,
        Counts: cute.Tensor,
        Out: cute.Tensor,
        LSE: cute.Tensor,
        Y: cute.Tensor,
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

        qk = tiled_mma(self.kv_rows, rows=self.rows)
        pv = tiled_mma(self.dim, b_major=OperandMajorMode.MN, rows=self.rows)

        self.kernel(
            Q,
            K,
            V,
            Routes,
            Starts,
            Masks,
            Counts,
            Out,
            LSE,
            Y,
            scale,
            int64_index_cast,
            qk,
            pv,
            layout(self.rows, self.dim),
            layout(self.kv_rows, self.dim),
            layout(self.rows, self.kv_rows),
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
        Routes: cute.Tensor,
        Starts: cute.Tensor,
        Masks: cute.Tensor,
        Counts: cute.Tensor,
        Out: cute.Tensor,
        LSE: cute.Tensor,
        Y: cute.Tensor,
        scale: Constexpr[float],
        int64_index_cast: Constexpr[bool],
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        q_layout: cute.ComposedLayout,
        kv_layout: cute.ComposedLayout,
        p_layout: cute.ComposedLayout,
    ) -> None:
        """Compute masked attention and log-sum-exp one K/V tile at a time.

        Each row tests its query bit before the online softmax update.
        For the two queries in ``route``, the logical attention mask is::

            K/V token    0 1 2 3 | 4 5 6 7 | 8 9 10 11
            q0 @10       x x x x | x x x x | x x  x  .
            q1 @11       . . . . | x x x x | x x  x  x

        A block maintains the running normalization and weighted sum for
        its query heads. Only selected tokens contribute to either quantity.
        """
        tid, _, _ = cute.arch.thread_idx()
        index_dtype = cl.Int64 if int64_index_cast else cl.Int32
        group, kv_head, _ = cute.arch.block_idx()

        sm = SmemAllocator()
        sq = shared_tile(sm, q_layout)
        sk = shared_tile(sm, kv_layout)
        sv = shared_tile(sm, kv_layout)
        sp = shared_tile(sm, p_layout)
        if cl.const_expr(self.span == 0):
            positions = sm.allocate_tensor(Int32, cute.make_layout(64))
            members = sm.allocate_tensor(Masks.element_type, cute.make_layout(64))
        columns = 512 if self.span else max(64, self.dim)
        tmem, ptr, barrier = allocate_tmem(sm, columns, self.threads)

        if cl.const_expr(self.rows == 64):
            lane_row = (tid // 32) * 16 + (tid % 2) * 8 + (tid % 32) // 4
            # Two lanes share a row, with opposite column parities.
            parity = (tid // 2) % 2
        else:
            lane_row = tid % 128
            parity = Int32(0)
        member_bit = Masks.element_type(1) << (
            (lane_row // self.heads) % Masks.element_type.width
        )
        gqa = Q.shape[1] // K.shape[1]
        row, head, valid_row = query_coords(
            lane_row, Q.shape[0], gqa, self.queries, self.heads
        )

        load_queries(
            ((Q, sq),),
            gqa,
            self.queries,
            self.heads,
            self.rows,
            self.threads,
            int64_index_cast,
        )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)

        if cl.const_expr(self.span > 0):
            # One 32-bit mask per query and offset, double buffered across iterations.
            masks = sm.allocate_tensor(Int32, cute.make_layout((16, 4, 2)))
            consumers = NamedBarrier(barrier_id=3, num_threads=128)

            shape = ((128, 32), 1, 1)
            tile = cute.make_layout(shape, stride=((65536, 1), 0, 0))
            result = cute.make_tensor(ptr + self.kv_rows, tile)
            ld = tc.make_tmem_copy(
                cute.make_copy_atom(tc.Ld32x32bOp(tc.Repetition.x32), Float32), result
            )
            st = tc.make_tmem_copy(
                cute.make_copy_atom(tc.St32x32bOp(tc.Repetition.x32), Float32), result
            )
            reader, writer = ld.get_slice(lane_row), st.get_slice(lane_row)
            buf = cute.make_rmem_tensor(
                reader.partition_D(cute.make_identity_tensor(shape)).shape, Float32
            )

            scale_log2 = Float32(scale * 1.4426950408889634)
            maximum = -Float32.inf
            denominator = Float32(0)
            count = Counts[group]
            selection = Routes, Starts, Masks, count
            total = (self.queries + count) * self.ratio

            if tid >= 128:
                cute.arch.setmaxregister_decrease(152)
            else:
                cute.arch.setmaxregister_increase(240)

            iters = cute.ceil_div(total, self.kv_rows)
            # The four loader warps gather K(i) during softmax/PV(i-1), then V(i)
            # during QK(i). The two CTA barriers protect the shared K and V buffers.
            for it in cl.range(iters + 1):
                addr = Int32(-1)
                if tid >= 128:
                    if it < iters:
                        addr = self._quad_route(
                            selection, masks[None, None, it % 2], it, lane_row
                        )
                        self._gather(K, sk, addr, kv_head, int64_index_cast)
                elif it > 0:
                    prev = (it - 1) % 2
                    scores = read_product(ptr, self.kv_rows, warp_group=True)
                    maximum, denominator, alpha, probs = self._quad_softmax(
                        scores,
                        masks[None, None, prev],
                        lane_row,
                        scale_log2,
                        maximum,
                        denominator,
                    )
                    packed = cute.make_rmem_tensor(self.kv_rows, BFloat16)
                    packed.store(probs.to(BFloat16))
                    store_row(packed, sp, lane_row, self.kv_rows)

                    if it > 1:
                        if cute.arch.vote_any_sync(alpha < Float32(1)):
                            for part in cl.range_constexpr(self.dim // 32):
                                t = cute.make_tensor(
                                    ptr + self.kv_rows + 32 * part, tile
                                )
                                cute.copy(ld, reader.partition_S(t), buf)
                                buf.store(buf.load() * alpha)
                                cute.copy(st, buf, writer.partition_D(t))
                            cute.arch.fence_view_async_tmem_store()

                    # Drain the score and optional rescaling loads at the same handoff.
                    finish_read()
                    consumers.arrive_and_wait()
                    accumulate_product(
                        pv,
                        sp,
                        transpose(sv),
                        ptr + self.kv_rows,
                        barrier,
                        1,
                        self.dim,
                        it > 1,
                        warp_group=True,
                    )
                cute.arch.sync_threads()

                if it < iters:
                    if tid >= 128:
                        self._gather(V, sv, addr, kv_head, int64_index_cast)
                    else:
                        accumulate_product(
                            qk,
                            sq,
                            sk,
                            ptr,
                            barrier,
                            0,
                            self.kv_rows,
                            False,
                            warp_group=True,
                        )
                cute.arch.sync_threads()

            if tid < 128:
                inv = Float32(1) / max(denominator, Float32(1))
                for part in cl.range_constexpr(self.dim // 32):
                    t = cute.make_tensor(ptr + self.kv_rows + 32 * part, tile)
                    cute.copy(ld, reader.partition_S(t), buf)
                    if valid_row:
                        values = cute.make_tensor(buf.iterator, cute.make_layout(32))
                        values.store(values.load() * inv)
                        store_output(
                            Out, Y, (index_dtype(row), head, 32 * part), values, 32
                        )
                finish_read()

                if valid_row:
                    lse = Float32(0)
                    if denominator > 0:
                        lse = maximum * Float32(0.6931471805599453) + cute.math.log(
                            denominator, fastmath=True
                        )
                    LSE[row, head] = lse

            cute.arch.sync_threads()
            tmem.free(ptr)
            return

        acc = cute.make_rmem_tensor(self.dim // self.parts, Float32)
        acc.fill(0)
        maximum = -Float32.inf
        denominator = Float32(0)
        count = Counts[group]
        selection = Routes, Starts, Masks, count
        total = self.queries * (self.ratio - 1) + count * self.ratio

        for begin in cl.range(0, total, 64):
            load_routes(selection, begin, positions, members, self.ratio, self.queries)
            prefetch_kv(
                K, V, positions, members, sk, sv, self.threads, int64_index_cast
            )
            cute.arch.cp_async_wait_group(0)

            scores = product(qk, sq, sk, ptr, barrier, 0, 64, rows=self.rows)
            for j in cl.range(64 // self.parts, unroll_full=True):
                x = -Float32.inf
                if valid_row and (members[self.parts * j + parity] & member_bit) != 0:
                    x = scores[j] * scale
                scores[j] = x

            new = scores.load().reduce(cute.ReductionOp.MAX, maximum, 0)
            if cl.const_expr(self.rows == 64):
                new = max(new, cute.arch.shuffle_sync_bfly(new, 2))
            safe = new
            if new == -Float32.inf:
                safe = Float32(0)

            alpha = cute.math.exp(maximum - safe, fastmath=True)
            probs = cute.math.exp(scores.load() - safe, fastmath=True)
            tile_sum = probs.reduce(cute.ReductionOp.ADD, Float32(0), 0)
            if cl.const_expr(self.rows == 64):
                tile_sum = tile_sum + cute.arch.shuffle_sync_bfly(tile_sum, 2)
            denominator = denominator * alpha + tile_sum
            maximum = new

            scores.store(probs)
            for j in cl.range(64 // self.parts, unroll_full=True):
                sp[lane_row, self.parts * j + parity] = BFloat16(scores[j])
            values = product(
                pv, sp, transpose(sv), ptr, barrier, 1, self.dim, rows=self.rows
            )
            acc.store(acc.load() * alpha + values.load())

        norm = denominator
        if norm == 0:
            norm = Float32(1)

        for part in cl.range_constexpr(self.dim // (8 * self.parts)):
            values = cute.make_rmem_tensor(8, Float32)
            if cl.const_expr(self.parts == 2):
                # The two lanes own alternating columns. Exchange four values
                # so each can store an aligned vector of eight BF16 outputs.
                for j in cl.range_constexpr(4):
                    lo = acc[part * 8 + j] / norm
                    hi = acc[part * 8 + j + 4] / norm
                    send = hi if parity == 0 else lo
                    peer = cute.arch.shuffle_sync_bfly(send, 2)
                    values[2 * j] = lo if parity == 0 else peer
                    values[2 * j + 1] = peer if parity == 0 else hi
            else:
                for j in cl.range_constexpr(8):
                    values[j] = acc[part * 8 + j] / norm

            if valid_row:
                offset = 8 * (self.parts * part + parity)
                store_output(Out, Y, (index_dtype(row), head, offset), values, 8)

        if valid_row:
            lse = Float32(0)
            if denominator > 0:
                lse = maximum + cute.math.log(denominator, fastmath=True)
            if parity == 0:
                LSE[row, head] = lse

        cute.arch.sync_threads()
        tmem.free(ptr)

    @cute.jit
    def _quad_route(
        self, selection: Selection, masks: cute.Tensor, step: Int32, loader_row: Int32
    ) -> Int32:
        """Transpose query bits into one 32-bit mask per query and token offset.

        Loader warp i handles offset i in 32 groups of four. Complete groups
        come first, followed by one group per query for its tail. For the
        first four lanes, lane 0 becomes the low bit of each ballot::

            lane               0   1   2   3        q0    q1
            start              0   4   8   8 (tail)
            bits at offset 0  01  11  10  01   ->  1011  0110
            bits at offset 3  01  11  10  00   ->  0011  0110

        At offset 3, q0's tail has ended and only q1 can see token 11.
        """
        routes, starts, members, count = selection
        group, _, _ = cute.arch.block_idx()
        lane, offset = loader_row % 32, loader_row // 32
        quad = step * 32 + lane

        addr, bits = Int32(-1), Int32(0)
        if quad < count:
            addr = starts[group, quad] + offset
            bits = Int32(members[group, quad])
        else:
            owner = quad - count
            row = group * self.queries + owner
            if owner < self.queries and row < routes.shape[0]:
                if offset < routes[row, routes.shape[1] - 1]:
                    bits = Int32(1) << owner
                    addr = routes[row, routes.shape[1] - 2] + offset

        for query in cl.range_constexpr(self.queries):
            word = cute.arch.vote_ballot_sync((bits & (1 << query)) != 0)
            if lane == query:
                masks[query, offset] = Int32(word)
        return addr

    @cute.jit
    def _quad_softmax(
        self,
        scores: cute.Tensor,
        masks: cute.Tensor,
        lane_row: Int32,
        scale_log2: Float32,
        maximum: Float32,
        denominator: Float32,
    ) -> tuple[Float32, Float32, Float32, cute.TensorSSA]:
        query = (lane_row // self.heads) % self.queries
        for offset in cl.range_constexpr(4):
            word = masks[query, offset]
            for item in cl.range_constexpr(32):
                if ((word >> item) & 1) == 0:
                    scores[item * 4 + offset] = -Float32.inf

        peak = scores.load().reduce(cute.ReductionOp.MAX, -Float32.inf, 0)
        new = max(maximum, peak * scale_log2)
        # Keep the old scale if the previous mass bounds the new peak.
        # This skips a TMEM rewrite while keeping a dominant BF16 weight exact.
        growth = new - maximum
        if growth < Float32(8) and cute.math.exp2(growth, fastmath=True) <= denominator:
            new = maximum

        safe = new
        if new == -Float32.inf:
            safe = Float32(0)
        alpha = cute.math.exp2(maximum - safe, fastmath=True)
        probs = cute.math.exp2(scores.load() * scale_log2 - safe, fastmath=True)
        tile_sum = probs.reduce(cute.ReductionOp.ADD, Float32(0), 0)
        return new, denominator * alpha + tile_sum, alpha, probs

    @cute.jit
    def _gather(
        self,
        src: cute.Tensor,
        dst: cute.Tensor,
        addr: Int32,
        kv_head: Int32,
        int64_index_cast: Constexpr[bool],
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        for item in cl.range_constexpr(32):
            pos = cute.arch.shuffle_sync(addr, item)
            copy_eight(
                src,
                dst,
                max(pos, 0),
                kv_head,
                item * 4 + (tid % 128) // 32,
                (tid % 32) * 8,
                pos >= 0,
                int64_index_cast,
            )

        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
