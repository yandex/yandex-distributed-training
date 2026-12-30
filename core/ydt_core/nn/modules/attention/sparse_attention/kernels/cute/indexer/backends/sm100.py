# mypy: disable-error-code="attr-defined,import-untyped,index,no-any-return,operator,type-var"
# CuTe specializes tensor ranks and scalar types that its Python annotations leave as unions.
# ruff: noqa: N803, PLR0915, PLR2004

import cuda.bindings.driver as cuda
import cutlass as cl
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32
from cutlass._mlir.dialects import nvvm
from cutlass.base_dsl.typing import Constexpr
from cutlass.cute.nvgpu import OperandMajorMode, cpasync
from cutlass.cute.nvgpu import tcgen05 as tc
from cutlass.cute.typing import Pointer
from cutlass.memory import SmemAllocator, TmemAllocator
from cutlass.pipeline import NamedBarrier

from ._common import load_tile, load_weights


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
    return cute.tile_to_shape(atom, (rows, columns), order=(0, 1))


@cute.jit
def product(
    mma: cute.TiledMma,
    a: cute.Tensor,
    b: cute.Tensor,
    ptr: Pointer,
    barrier: Pointer,
    phase: cl.Int32,
    n: Constexpr[int],
) -> None:
    tid, _, _ = cute.arch.thread_idx()
    # All producers publish before the asynchronous proxy reads shared operands.
    cute.experimental.iket.range_push("mma_sync")
    cute.arch.sync_threads()
    cute.experimental.iket.range_pop()
    cute.arch.fence_proxy("async.shared", space="cta")
    if tid // 32 == 0:
        _issue_product(mma, a, b, ptr, barrier, n)
    cute.experimental.iket.range_push("mma_wait")
    cute.arch.mbarrier_wait(barrier, phase)
    cute.experimental.iket.range_pop()


@cute.jit
def _issue_product(
    mma: cute.TiledMma,
    a: cute.Tensor,
    b: cute.Tensor,
    ptr: Pointer,
    barrier: Pointer,
    n: Constexpr[int],
) -> None:
    am = mma.make_fragment_A(mma.get_slice(0).partition_A(a))
    bm = mma.make_fragment_B(mma.get_slice(0).partition_B(b))
    acc = mma.make_fragment_C(mma.partition_shape_C((128, n)))
    acc = cute.make_tensor(ptr, acc.layout)
    cute.experimental.iket.range_push("mma_issue")
    mma.set(tc.Field.ACCUMULATE, False)
    cute.gemm(mma, acc, am[None, None, 0], bm[None, None, 0], acc)
    mma.set(tc.Field.ACCUMULATE, True)
    for kk in cl.range_constexpr(1, cute.size(am.shape[2])):
        cute.gemm(mma, acc, am[None, None, kk], bm[None, None, kk], acc)
    with cute.arch.elect_one():
        tc.commit(barrier)
    cute.experimental.iket.range_pop()


@cute.jit
def read_product(
    ptr: Pointer,
    offset: cl.Int32,
    columns: Constexpr[int],
    repetition: Constexpr[tc.Repetition] = tc.Repetition.x8,
) -> cute.Tensor:
    tid, _, _ = cute.arch.thread_idx()
    read_acc = cute.make_tensor(
        ptr + offset,
        cute.make_layout(((128, columns), 1, 1), stride=((65536, 1), 0, 0)),
    )
    cp = tc.make_tmem_copy(
        cute.make_copy_atom(tc.Ld32x32bOp(repetition), Float32), read_acc
    )
    thread = cp.get_slice(tid % 128)
    source = thread.partition_S(read_acc)
    coordinates = thread.partition_D(cute.make_identity_tensor(((128, columns), 1, 1)))
    # TMEM's source layout includes packed bits, not the register element count.
    values = cute.make_rmem_tensor(coordinates.shape, Float32)
    cute.experimental.iket.range_push("tmem_read")
    cute.copy(cp, source, values)
    cute.experimental.iket.range_pop()
    return cute.make_tensor(values.iterator, cute.make_layout(columns))


@cute.jit
def _release_stage(consumed: Pointer) -> None:
    cute.arch.fence_view_async_tmem_load()
    nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC)
    cute.arch.mbarrier_arrive(consumed)


class Score:
    def __init__(
        self, heads: int, dim: int, prefix_stride: int, *, paired: bool = False
    ) -> None:
        self.heads = heads
        self.dim = dim
        self.prefix_stride = prefix_stride
        self.paired = paired
        self.n = 256 if paired else max(128, 4 * heads)
        self.block_q = self.n // heads
        self.pipelined = dim == 128 and heads >= 8
        self.threads = 320 if self.pipelined else 128
        self.stages = 2 if self.pipelined else 1
        self.key_tiles = (32 if heads <= 16 else 128) if self.pipelined else 8
        self.read_cols = max(32, heads)
        self.k_stages = self.stages
        if paired:
            # Eight H32 queries fill N=256. Four K loads can be in flight
            # while the two TMEM buffers hold the most recent MMA results.
            self.k_stages = 4
            self.key_tiles = 256
            self.read_cols = 64
        self.store_unroll = 1 if heads < 4 else 4
        self.reduce_steps = heads.bit_length() - 1

    @cute.jit
    def __call__(
        self,
        Q: cute.Tensor,
        K: cute.Tensor,
        Map: cute.Tensor,
        Scores: cute.Tensor,
        Weights: cute.Tensor | None,
        scale: Constexpr[float],
        int64_index_cast: Constexpr[bool],
        stream: cuda.CUstream,
    ) -> None:
        q_layout = layout(self.n, self.dim)
        k_layout = layout(128, self.dim)
        q = cute.make_tensor(
            Q.iterator,
            cute.make_layout((Q.shape[0] * self.heads, self.dim), stride=(self.dim, 1)),
        )
        k = cute.make_tensor(
            K.iterator, cute.make_layout((K.shape[0], self.dim), stride=(self.dim, 1))
        )
        aq, q = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), q, q_layout, (self.n, self.dim)
        )
        ak, k = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), k, k_layout, (128, self.dim)
        )
        self.kernel(
            q,
            k,
            Map,
            Scores,
            Weights,
            scale,
            int64_index_cast,
            tiled_mma(self.n),
            q_layout,
            k_layout,
            aq,
            ak,
        ).launch(
            grid=(
                Map.shape[0],
                cute.ceil_div(Scores.shape[1], 128 * self.key_tiles),
                1,
            ),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(  # noqa: PLR0912
        self,
        Q: cute.Tensor,
        K: cute.Tensor,
        Map: cute.Tensor,
        Scores: cute.Tensor,
        Weights: cute.Tensor | None,
        scale: Constexpr[float],
        int64_index_cast: Constexpr[bool],
        mma: cute.TiledMma,
        q_layout: cute.ComposedLayout,
        k_layout: cute.ComposedLayout,
        aq: cute.CopyAtom,
        ak: cute.CopyAtom,
    ) -> None:
        cute.experimental.iket.range_push("indexer_score")
        tid, _, _ = cute.arch.thread_idx()
        tile, key_group, _ = cute.arch.block_idx()
        first_key_tile = key_group * self.key_tiles
        first = Map[tile, 0]
        end = Map[tile, 1]
        key_start = Map[tile, 2]
        key_count = min(Map[tile, 3], Scores.shape[1])
        doc_position = cl.Uint32(Map[tile, 4])
        last_count = min(
            key_count,
            Int32((doc_position + cl.Uint32(end - first)) // self.prefix_stride),
        )
        if first >= 0 and first_key_tile * 128 < last_count:
            cute.experimental.iket.range_push("setup")
            sm = SmemAllocator()
            weights = None
            if cl.const_expr(Weights is not None):
                weights = load_weights(sm, tid, Weights, first, end, self.n, self.heads)
            sq = sm.allocate_tensor(
                BFloat16,
                q_layout.outer,
                byte_alignment=128,
                swizzle=q_layout.inner,
            )
            sk = sm.allocate_tensor(
                BFloat16,
                cute.make_layout(self.k_stages * 128 * self.dim),
                byte_alignment=128,
                swizzle=k_layout.inner,
            )
            load_barrier = sm.allocate_array(cl.Int64, self.k_stages)
            barrier = sm.allocate_array(cl.Int64, self.k_stages)
            consumed = sm.allocate_array(cl.Int64, self.stages)
            holder = sm.allocate_array(Int32, 1)
            if tid == 0:
                for stage in cl.range_constexpr(self.k_stages):
                    cute.arch.mbarrier_init(barrier + stage, 1)
                    cute.arch.mbarrier_init(load_barrier + stage, 1)
                    if cl.const_expr(self.pipelined and stage < self.stages):
                        cute.arch.mbarrier_init(consumed + stage, 256)
            cute.arch.mbarrier_init_fence()
            tmem = TmemAllocator(
                holder,
                barrier_for_retrieve=NamedBarrier(
                    barrier_id=1, num_threads=self.threads
                ),
            )
            tmem.allocate(self.stages * self.n)
            tmem.wait_for_alloc()
            ptr = tmem.retrieve_ptr(Float32)
            tmem.relinquish_alloc_permit()
            cute.experimental.iket.range_pop()
            if cl.const_expr(self.pipelined):
                warp = tid // 32
                cache_weights = cl.const_expr(
                    (self.paired or self.heads == 64) and weights is not None
                )
                unroll = self.k_stages if cache_weights else 1
                tiles = min(
                    self.key_tiles, cute.ceil_div(last_count, 128) - first_key_tile
                )

                # A shared K slot is reusable as soon as its MMA completes. Its TMEM
                # result lives until both consumer warpgroups have read their columns.
                if warp == 8:
                    for t in cl.range(tiles, unroll=unroll):
                        stage, phase = t % self.k_stages, (t // self.k_stages) % 2
                        if t >= self.k_stages:
                            cute.arch.mbarrier_wait(barrier + stage, 1 - phase)
                        k_tile = cute.make_tensor(
                            sk.iterator + stage * 128 * self.dim, k_layout.outer
                        )
                        nbytes = 128 * self.dim * 2
                        if t == 0:
                            nbytes = (self.n + 128) * self.dim * 2
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                load_barrier + stage, nbytes
                            )
                        if t == 0:
                            load_tile(
                                aq,
                                Q,
                                sq,
                                first * self.heads,
                                load_barrier + stage,
                                self.n,
                                self.dim,
                            )
                        load_tile(
                            ak,
                            K,
                            k_tile,
                            key_start + (first_key_tile + t) * 128,
                            load_barrier + stage,
                            128,
                            self.dim,
                        )
                if warp == 9:
                    for t in cl.range(tiles, unroll=unroll):
                        stage, phase = t % self.k_stages, (t // self.k_stages) % 2
                        if t >= self.stages:
                            cute.arch.mbarrier_wait(
                                consumed + t % self.stages, 1 - (t // self.stages) % 2
                            )
                        cute.experimental.iket.range_push("k_wait")
                        cute.arch.mbarrier_wait(load_barrier + stage, phase)
                        cute.experimental.iket.range_pop()
                        nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
                        k_tile = cute.make_tensor(
                            sk.iterator + stage * 128 * self.dim, k_layout.outer
                        )
                        _issue_product(
                            mma,
                            k_tile,
                            sq,
                            ptr + (t % self.stages) * self.n,
                            barrier + stage,
                            self.n,
                        )
                if warp < 8:
                    group_id = tid // 128
                    repetition = (
                        tc.Repetition.x64 if self.heads == 64 else tc.Repetition.x32
                    )
                    parts = self.n // (self.read_cols * 2)
                    store_weights = weights
                    if cl.const_expr(cache_weights):
                        # Short TMEM reads leave room for all 128 weights per consumer.
                        repetition = (
                            tc.Repetition.x8 if self.paired else tc.Repetition.x16
                        )
                        store_weights = cute.make_rmem_tensor(
                            cute.make_layout(self.n // 2), Float32
                        )
                        for part in cl.range_constexpr(parts):
                            row = (part * 2 + group_id) * self.read_cols
                            for head in cl.range_constexpr(self.read_cols):
                                dst = part * self.read_cols + head
                                store_weights[dst] = weights[row + head]
                    for t in cl.range(tiles, unroll=unroll):
                        stage, phase = t % self.k_stages, (t // self.k_stages) % 2
                        key = (first_key_tile + t) * 128 + tid % 128
                        cute.experimental.iket.range_push("mma_wait")
                        cute.arch.mbarrier_wait(barrier + stage, phase)
                        cute.experimental.iket.range_pop()
                        nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
                        for part in cl.range_constexpr(parts):
                            chunk = part * 2 + group_id
                            values = read_product(
                                ptr + (t % self.stages) * self.n,
                                chunk * self.read_cols,
                                self.read_cols,
                                repetition,
                            )
                            if cl.const_expr(cache_weights and part == parts - 1):
                                # The MMA can reuse TMEM while the final row reduces in registers.
                                _release_stage(consumed + t % self.stages)
                            self._store(
                                values,
                                store_weights,
                                Scores,
                                scale,
                                int64_index_cast,
                                first,
                                end,
                                key_count,
                                doc_position,
                                key,
                                chunk,
                                part if cache_weights else None,
                            )
                        if cl.const_expr(not cache_weights):
                            _release_stage(consumed + t % self.stages)
            else:
                sk = cute.make_tensor(sk.iterator, k_layout.outer)
                cute.experimental.iket.range_push("q_load")
                if tid // 32 == 0:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            load_barrier, (self.n + 128) * self.dim * 2
                        )
                    load_tile(
                        aq, Q, sq, first * self.heads, load_barrier, self.n, self.dim
                    )
                    load_tile(
                        ak,
                        K,
                        sk,
                        key_start + first_key_tile * 128,
                        load_barrier,
                        128,
                        self.dim,
                    )
                cute.experimental.iket.range_pop()
                for key_tile in cl.range(  # type: ignore[call-overload]
                    first_key_tile,
                    min(
                        first_key_tile + self.key_tiles, cute.ceil_div(last_count, 128)
                    ),
                    unroll=1,
                ):
                    cute.experimental.iket.range_push("k_wait")
                    cute.arch.mbarrier_wait(
                        load_barrier, (key_tile - first_key_tile) % 2
                    )
                    cute.experimental.iket.range_pop()
                    product(
                        mma,
                        sk,
                        sq,
                        ptr,
                        barrier,
                        (key_tile - first_key_tile) % 2,
                        self.n,
                    )
                    if (
                        (key_tile + 1) * 128 < last_count
                        and key_tile + 1 < first_key_tile + self.key_tiles
                    ):
                        cute.experimental.iket.range_push("k_prefetch")
                        if tid // 32 == 0:
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(
                                    load_barrier, 128 * self.dim * 2
                                )
                            load_tile(
                                ak,
                                K,
                                sk,
                                key_start + (key_tile + 1) * 128,
                                load_barrier,
                                128,
                                self.dim,
                            )
                        cute.experimental.iket.range_pop()
                    key = key_tile * 128 + tid
                    # Expose independent stores to hide dynamic row-stride arithmetic.
                    for chunk in cl.range(
                        self.n // self.read_cols, unroll=self.store_unroll
                    ):
                        values = read_product(
                            ptr, chunk * self.read_cols, self.read_cols
                        )
                        self._store(
                            values,
                            weights,
                            Scores,
                            scale,
                            int64_index_cast,
                            first,
                            end,
                            key_count,
                            doc_position,
                            key,
                            chunk,
                        )
                    # Every consumer must finish before the next MMA overwrites TMEM.
                    cute.arch.sync_threads()
            cute.arch.sync_threads()
            tmem.free(ptr)
        cute.experimental.iket.range_pop()

    @cute.jit
    def _reduce_pair(
        self, values: cute.Tensor, weights: cute.Tensor, part: Constexpr[int]
    ) -> None:
        # Interleave two independent FP32x2 accumulators per row to hide FMA latency.
        sums = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        sums.fill(Float32(0))
        for group in cl.range_constexpr(8):
            for pair in cl.range_constexpr(4):
                i = group * 4 + (pair % 2) * self.heads + (pair // 2) * 2
                w = part * self.read_cols + i
                j = pair * 2
                sums[j], sums[j + 1] = cute.arch.fma_packed_f32x2(
                    (max(values[i], Float32(0)), max(values[i + 1], Float32(0))),
                    (weights[w], weights[w + 1]),
                    (sums[j], sums[j + 1]),
                )
        for row in cl.range_constexpr(2):
            j = row * 2
            x, y = cute.arch.add_packed_f32x2(
                (sums[j], sums[j + 1]), (sums[j + 4], sums[j + 5])
            )
            values[row * self.heads] = x + y

    @cute.jit
    def _store(
        self,
        values: cute.Tensor,
        weights: cute.Tensor | None,
        Scores: cute.Tensor,
        scale: Constexpr[float],
        int64_index_cast: Constexpr[bool],
        first: Int32,
        end: Int32,
        key_count: Int32,
        doc_position: cl.Uint32,
        key: Int32,
        chunk: Int32,
        cached_part: Constexpr[int | None] = None,
    ) -> None:
        index_dtype = cl.Int64 if int64_index_cast else cl.Int32
        cute.experimental.iket.range_push("head_reduce_store")
        if cl.const_expr(self.paired):
            self._reduce_pair(values, weights, cached_part)
        # All heads of a query stay in one lane; keys are coalesced.
        for local_query in cl.range_constexpr(self.read_cols // self.heads):
            query = chunk * (self.read_cols // self.heads) + local_query
            if cl.const_expr(not self.paired):
                weight_row = query if cached_part is None else cached_part
                for head in cl.range_constexpr(self.heads):
                    index = local_query * self.heads + head
                    values[index] = max(values[index], Float32(0))
                    if cl.const_expr(weights is not None):
                        values[index] = (
                            values[index] * weights[weight_row * self.heads + head]
                        )
                # A balanced tree retains the H4 summation order.
                for step in cl.range_constexpr(self.reduce_steps):
                    for head in cl.range_constexpr(self.heads >> (step + 1)):
                        left = local_query * self.heads + (head << (step + 1))
                        values[left] = values[left] + values[left + (1 << step)]
            count = min(
                key_count,
                Int32((doc_position + cl.Uint32(query + 1)) // self.prefix_stride),
            )
            if first + query < end and key < count:
                Scores[index_dtype(first + query), key] = (
                    values[local_query * self.heads] * scale
                )
        cute.experimental.iket.range_pop()
