# mypy: disable-error-code="attr-defined,import-untyped,index,no-any-return,operator,type-var,union-attr"
# CuTe specializes tensor ranks and scalar types that its Python annotations leave as unions.
# ruff: noqa: N803, PLR0912, PLR0915

import cuda.bindings.driver as cuda
import cutlass as cl
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32
from cutlass.base_dsl.typing import Constexpr
from cutlass.cute.nvgpu import OperandMajorMode, cpasync
from cutlass.cute.nvgpu import warpgroup as wg
from cutlass.cute.typing import Pointer
from cutlass.memory import SmemAllocator
from cutlass.tensor_utils import LayoutEnum
from cutlass.utils import hopper_helpers as hopper

from ._common import load_tile, load_weights

_HEADS_PER_LANE = 2


@cute.jit
def rowcol(t: cute.Tensor) -> cute.Tensor:
    layout = t.layout
    return cute.make_tensor(
        t.iterator,
        cute.make_layout(
            (
                (layout.shape[0][1], layout.shape[1]),
                (layout.shape[0][0], layout.shape[0][2], layout.shape[2]),
            ),
            stride=(
                (layout.stride[0][1], layout.stride[1]),
                (layout.stride[0][0], layout.stride[0][2], layout.stride[2]),
            ),
        ),
    )


class Score:
    def __init__(self, heads: int, dim: int, prefix_stride: int) -> None:
        self.heads = heads
        self.dim = dim
        self.prefix_stride = prefix_stride
        self.n = max(128, 4 * heads)
        self.block_q = self.n // heads
        self.interleave = heads > _HEADS_PER_LANE
        self.query_tile = (2, 4, heads // 2, dim) if self.interleave else (self.n, dim)
        self.partials = min(heads, 4)
        self.reduce_steps = self.partials.bit_length() - 1
        self.key_tiles = 32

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
        mma = hopper.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            Float32,
            (1, 1, 1),
            (64, self.n),
        )
        atom = wg.make_smem_layout_atom(
            hopper.get_smem_layout_atom(LayoutEnum.ROW_MAJOR, BFloat16, self.dim),
            BFloat16,
        )
        # Keep all rows of a 128-byte stripe contiguous for the TMA transfer.
        q_layout = cute.tile_to_shape(atom, (self.n, self.dim), order=(0, 1))
        k_layout = cute.tile_to_shape(atom, (64, self.dim), order=(0, 1))
        # WGMMA gives each lane two adjacent columns out of every eight.
        # Interleave four queries in pairs of heads so that each lane owns
        # complete queries, as in the SM100 TMEM reads.
        if cl.const_expr(self.interleave):
            q = cute.make_tensor(
                Q.iterator,
                cute.make_layout(
                    (2, Q.shape[0], self.heads // 2, self.dim),
                    stride=(self.dim, self.heads * self.dim, 2 * self.dim, 1),
                ),
            )
            q_perm = cute.composition(
                q_layout,
                cute.make_layout(self.query_tile, stride=(1, 2, 8, self.n)),
            )
        else:
            q = cute.make_tensor(
                Q.iterator,
                cute.make_layout(
                    (Q.shape[0] * self.heads, self.dim), stride=(self.dim, 1)
                ),
            )
            q_perm = q_layout
        aq, q = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), q, q_perm, self.query_tile
        )
        k = cute.make_tensor(
            K.iterator, cute.make_layout((K.shape[0], self.dim), stride=(self.dim, 1))
        )
        ak, k = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), k, k_layout, (64, self.dim)
        )
        self.kernel(
            q,
            k,
            Map,
            Scores,
            Weights,
            scale,
            int64_index_cast,
            mma,
            q_layout,
            k_layout,
            aq,
            ak,
            q_perm,
        ).launch(
            grid=(
                Map.shape[0],
                cute.ceil_div(Scores.shape[1], 64 * self.key_tiles),
                1,
            ),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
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
        q_perm: cute.ComposedLayout,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        index_dtype = cl.Int64 if int64_index_cast else cl.Int32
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
        if first >= 0 and first_key_tile * 64 < last_count:
            sm = SmemAllocator()
            sq = sm.allocate_tensor(
                BFloat16, q_layout.outer, byte_alignment=128, swizzle=q_layout.inner
            )
            sk = sm.allocate_tensor(
                BFloat16, k_layout.outer, byte_alignment=128, swizzle=k_layout.inner
            )
            barrier = sm.allocate_array(cl.Int64, 1)
            if tid == 0:
                cute.arch.mbarrier_init(barrier, 1)
            if cl.const_expr(Weights is not None):
                sw = load_weights(sm, tid, Weights, first, end, self.n, self.heads)
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()
            thread = mma.get_slice(tid)
            a = thread.make_fragment_A(thread.partition_A(sk))
            b = thread.make_fragment_B(thread.partition_B(sq))
            acc = cute.make_rmem_tensor(thread.partition_shape_C((64, self.n)), Float32)
            values = rowcol(acc)
            coords = rowcol(thread.partition_C(cute.make_identity_tensor((64, self.n))))
            if tid // 32 == 0:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        barrier, (self.n + 64) * self.dim * 2
                    )
                load_tile(
                    ak, K, sk, key_start + first_key_tile * 64, barrier, 64, self.dim
                )
                if cl.const_expr(self.interleave):
                    self._load_queries(aq, Q, sq, first, q_perm, barrier)
                else:
                    load_tile(aq, Q, sq, first * self.heads, barrier, self.n, self.dim)
            weights = None
            if cl.const_expr(Weights is not None):
                weights = cute.make_rmem_tensor(cute.size(values.shape[1]), Float32)
                for col in cl.range_constexpr(cute.size(values.shape[1])):
                    weight_row, head = self._query_head(coords[0, col][1])
                    weights[col] = sw[weight_row * self.heads + head]
            for key_tile in cl.range(  # type: ignore[call-overload]
                first_key_tile,
                min(first_key_tile + self.key_tiles, cute.ceil_div(last_count, 64)),
                unroll=1,
            ):
                cute.arch.mbarrier_wait(barrier, (key_tile - first_key_tile) % 2)
                wg.fence()
                op = cute.make_mma_atom(mma.op)
                op.set(wg.Field.ACCUMULATE, False)
                for kk in cl.range_constexpr(cute.size(a.shape[2])):
                    cute.gemm(op, acc, a[None, None, kk], b[None, None, kk], acc)
                    op.set(wg.Field.ACCUMULATE, True)
                wg.commit_group()
                wg.wait_group(0)
                # Every warp must release sk before the next TMA overwrites it.
                cute.arch.sync_threads()
                if (
                    key_tile + 1
                ) * 64 < last_count and key_tile + 1 < first_key_tile + self.key_tiles:
                    if tid // 32 == 0:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                barrier, 64 * self.dim * 2
                            )
                        load_tile(
                            ak,
                            K,
                            sk,
                            key_start + (key_tile + 1) * 64,
                            barrier,
                            64,
                            self.dim,
                        )
                for r in cl.range_constexpr(cute.size(values.shape[0])):
                    key = key_tile * 64 + coords[r, 0][0]
                    for group in cl.range_constexpr(
                        cute.size(values.shape[1]) // self.heads
                    ):
                        col = group * self.heads
                        score = self._reduce(values[r, None], weights, col)
                        query = self._query_head(coords[r, col][1])[0]
                        count = Int32(
                            (doc_position + cl.Uint32(query + 1)) // self.prefix_stride
                        )
                        if first + query < end and key < min(key_count, count):
                            Scores[index_dtype(first + query), key] = score * scale

    @cute.jit
    def _load_queries(
        self,
        aq: cute.CopyAtom,
        Q: cute.Tensor,
        sq: cute.Tensor,
        first: Int32,
        q_perm: cute.ComposedLayout,
        barrier: Pointer,
    ) -> None:
        for group in cl.range_constexpr(self.block_q // 4):
            offset = sq.layout((group * 4 * self.heads, 0))
            dst = cute.make_tensor(sq.iterator + offset, q_perm.outer)
            tile = cute.local_tile(
                cute.domain_offset((0, first + group * 4, 0, 0), Q),
                self.query_tile,
                (0, 0, 0, 0),
            )
            s, g = cpasync.tma_partition(
                aq,
                0,
                cute.make_layout(1),
                cute.group_modes(dst, 0, 4),
                cute.group_modes(tile, 0, 4),
            )
            cute.copy(aq, g, s, tma_bar_ptr=barrier)

    @cute.jit
    def _reduce(
        self, values: cute.Tensor, weights: cute.Tensor | None, col: Constexpr[int]
    ) -> Float32:
        # Interleave independent scalar FP32 accumulators on Hopper.
        sums = cute.make_rmem_tensor(self.partials, Float32)
        sums.fill(Float32(0))
        for part in cl.range_constexpr(self.heads // self.partials):
            for j in cl.range_constexpr(self.partials):
                index = col + part * self.partials + j
                value = max(values[index], Float32(0))
                if cl.const_expr(weights is not None):
                    value = value * weights[index]
                sums[j] += value
        for step in cl.range_constexpr(self.reduce_steps):
            for pair in cl.range_constexpr(self.partials >> (step + 1)):
                left = pair << (step + 1)
                sums[left] += sums[left + (1 << step)]
        return sums[0]

    @cute.jit
    def _query_head(self, qh: Int32) -> tuple[Int32, Int32]:
        if cl.const_expr(not self.interleave):
            return qh // self.heads, qh % self.heads
        else:
            query = qh // (4 * self.heads) * 4 + qh // 2 % 4
            head = (qh // 8 * 2 + qh % 2) % self.heads
            return query, head
