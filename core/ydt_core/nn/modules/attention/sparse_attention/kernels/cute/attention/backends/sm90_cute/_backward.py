# mypy: disable-error-code="assignment,attr-defined,import-untyped,index,no-any-return,operator"
# CuTe specializes tensor ranks and scalar types that its Python annotations leave as unions.
# ruff: noqa: N803, PLR0912, PLR0915, PLR2004

import cuda.bindings.driver as cuda
import cutlass as cl
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32
from cutlass.base_dsl.typing import Constexpr
from cutlass.cute.nvgpu import warpgroup as wg
from cutlass.memory import SmemAllocator
from cutlass.utils import LayoutEnum
from cutlass.utils import hopper_helpers as hopper

from .._merge import launch_merge  # noqa: TID252
from .._tiles import (  # noqa: TID252
    attention_grid,
    copy_eight,
    load_queries,
    query_coords,
    shared_tile,
    transpose,
)
from ._forward import mma, route_lookup, rowcol


class Backward:
    def __init__(
        self, dim: int, ratio: int, group: int, heads: int, *, merge_blocks: int
    ) -> None:
        self.d, self.ratio, self.g, self.h = dim, ratio, group, heads
        self.merge_blocks = merge_blocks

    @cute.jit
    def __call__(
        self,
        Q: cute.Tensor,
        K: cute.Tensor,
        V: cute.Tensor,
        GO: cute.Tensor,
        LSE: cute.Tensor,
        Delta: cute.Tensor,
        Out: cute.Tensor,
        R: cute.Tensor,
        S: cute.Tensor,
        M: cute.Tensor,
        C: cute.Tensor,
        DQ: cute.Tensor,
        DK: cute.Tensor,
        DV: cute.Tensor,
        scale: Constexpr[float],
        int64_index_cast: Constexpr[bool],
        stream: cuda.CUstream,
    ) -> None:
        launch_merge((R, S, M, C), K.shape[0], self.g, stream, blocks=self.merge_blocks)

        qk = hopper.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            wg.OperandMajorMode.K,  # type: ignore[arg-type]
            wg.OperandMajorMode.K,  # type: ignore[arg-type]
            Float32,
            (2, 1, 1),
            (64, 64),
        )
        dq = hopper.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            wg.OperandMajorMode.K,  # type: ignore[arg-type]
            wg.OperandMajorMode.MN,  # type: ignore[arg-type]
            Float32,
            (2, 1, 1),
            (64, self.d),
        )
        dkv = hopper.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            wg.OperandMajorMode.MN,  # type: ignore[arg-type]
            wg.OperandMajorMode.MN,  # type: ignore[arg-type]
            Float32,
            (1, 2, 1),
            (64, self.d // 2),
        )
        atom = wg.make_smem_layout_atom(
            hopper.get_smem_layout_atom(LayoutEnum.ROW_MAJOR, BFloat16, self.d),
            BFloat16,
        )
        layout = cute.tile_to_shape(atom, (64, self.d), order=(1, 0))
        patom = wg.make_smem_layout_atom(
            hopper.get_smem_layout_atom(LayoutEnum.ROW_MAJOR, BFloat16, 64), BFloat16
        )
        qlayout = cute.tile_to_shape(atom, (128, self.d), order=(1, 0))
        playout = cute.tile_to_shape(patom, (128, 64), order=(1, 0))
        self.kernel(
            Q,
            K,
            V,
            GO,
            LSE,
            Delta,
            Out,
            R,
            S,
            M,
            C,
            DQ,
            DK,
            DV,
            scale,
            int64_index_cast,
            qk,
            dq,
            dkv,
            layout,
            qlayout,
            playout,
        ).launch(
            grid=attention_grid(Q, K, self.g, self.h),
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.jit
    def prefetch(
        self,
        K: cute.Tensor,
        V: cute.Tensor,
        R: cute.Tensor,
        S: cute.Tensor,
        M: cute.Tensor,
        count: cl.Int32,
        group: cl.Int32,
        kh: cl.Int32,
        begin: cl.Int32,
        tail: Constexpr[int],
        phase: Constexpr[int],
        sk: cute.Tensor,
        sv: cute.Tensor,
        positions: cute.Tensor,
        membership: cute.Tensor,
        int64_index_cast: Constexpr[bool],
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        index_dtype = cl.Int64 if int64_index_cast else cl.Int32
        n = R.shape[0]
        topk = R.shape[1] - 3
        for part in cl.range_constexpr(2):
            offset = tid % 32 + part * 32
            if cl.const_expr(phase == 1 and 64 % self.ratio == 0 and self.ratio > 1):
                offset *= self.ratio
            slot = begin + offset
            # A zero word can be live in the other warpgroup. Mark padding
            # with a position that stays negative after adding the in-group offset.
            pos, bits = Int32(-self.ratio), M.element_type(0)
            if cl.const_expr(phase == 0):
                owner = slot // max(1, self.ratio - 1)
                row = group * self.g + owner
                off = slot % max(1, self.ratio - 1)
                if owner < self.g and row < n:
                    if off < R[index_dtype(row), topk + 2]:
                        pos = R[index_dtype(row), topk + 1] + off
                        bits = M.element_type(1) << (owner % M.element_type.width)
                        if cl.const_expr(self.g == 128):
                            if owner // 64 != tid // 128:
                                bits = M.element_type(0)
            else:
                ii = (slot - tail) // self.ratio
                if ii < count and offset < 64:
                    pos = S[index_dtype(group), ii] + (slot - tail) % self.ratio
                    if cl.const_expr(self.g != 128):
                        bits = M[index_dtype(group), ii]
                    elif cl.const_expr(self.d == 256):
                        # Each warpgroup owns a window of width 64 * capacity.
                        width = M.shape[1]
                        if (tid < 128 and ii < width) or (
                            tid >= 128 and ii >= count - width
                        ):
                            bits = M[index_dtype(2 * group + tid // 128), ii % width]
                if cl.const_expr(self.g == 128 and self.d == 128):
                    # For D128, issuing the mask load independently of the
                    # start load shortens the gather's critical path.
                    width = M.shape[1]
                    half = tid // 128
                    length = count
                    if length > width:
                        length = Int32(width)
                    base = half * (count - length)
                    if cl.Uint32(ii - base) < cl.Uint32(length) and offset < 64:
                        bits = M[index_dtype(2 * group + half), ii % width]
            positions[part] = pos
            membership[part] = bits
        for i in cl.range_constexpr(64 * self.d // (256 * 8)):
            index = (tid + i * 256) * 8
            rr, dd = index // self.d, index % self.d
            pos = route_lookup(positions, rr, phase == 1, self.ratio, 64)
            if cl.const_expr(phase == 1 and 64 % self.ratio == 0 and self.ratio > 1):
                pos += rr % self.ratio
            valid = pos >= 0
            copy_eight(K, sk, pos, kh, rr, dd, valid, int64_index_cast)
            copy_eight(V, sv, pos, kh, rr, dd, valid, int64_index_cast)
        cute.arch.cp_async_commit_group()

    @cute.kernel
    def kernel(
        self,
        Q: cute.Tensor,
        K: cute.Tensor,
        V: cute.Tensor,
        GO: cute.Tensor,
        LSE: cute.Tensor,
        Delta: cute.Tensor,
        Out: cute.Tensor,
        R: cute.Tensor,
        S: cute.Tensor,
        M: cute.Tensor,
        C: cute.Tensor,
        DQ: cute.Tensor,
        DK: cute.Tensor,
        DV: cute.Tensor,
        scale: Constexpr[float],
        int64_index_cast: Constexpr[bool],
        qk: cute.TiledMma,
        dqmma: cute.TiledMma,
        kv: cute.TiledMma,
        layout: cute.ComposedLayout,
        qlayout: cute.ComposedLayout,
        playout: cute.ComposedLayout,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        index_dtype = cl.Int64 if int64_index_cast else cl.Int32
        group, kh, _ = cute.arch.block_idx()
        n = Q.shape[0]
        gqa = Q.shape[1] // K.shape[1]
        alloc = SmemAllocator()
        sq = shared_tile(alloc, qlayout)
        sg = shared_tile(alloc, qlayout)
        sk = shared_tile(alloc, layout)
        sv = shared_tile(alloc, layout)
        sp = shared_tile(alloc, playout)
        ss = shared_tile(alloc, playout)
        positions = cute.make_rmem_tensor(2, Int32)
        membership = cute.make_rmem_tensor(2, M.element_type)
        np = cute.make_rmem_tensor(2, Int32)
        nm = cute.make_rmem_tensor(2, M.element_type)
        np.fill(0)
        nm.fill(0)
        load_queries(
            ((Q, sq), (GO, sg)), gqa, self.g, self.h, 128, 256, int64_index_cast
        )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        tq, td, tk = qk.get_slice(tid), dqmma.get_slice(tid), kv.get_slice(tid)
        qa = tq.make_fragment_A(tq.partition_A(sq))
        ga = tq.make_fragment_A(tq.partition_A(sg))
        da = td.make_fragment_A(td.partition_A(ss))
        ska = tk.make_fragment_A(tk.partition_A(transpose(ss)))
        pka = tk.make_fragment_A(tk.partition_A(transpose(sp)))
        qkb = tk.make_fragment_B(tk.partition_B(transpose(sq)))
        gkb = tk.make_fragment_B(tk.partition_B(transpose(sg)))
        scores = cute.make_rmem_tensor(tq.partition_shape_C((128, 64)), Float32)
        dp = cute.make_rmem_tensor(tq.partition_shape_C((128, 64)), Float32)
        gradq = cute.make_rmem_tensor(td.partition_shape_C((128, self.d)), Float32)
        gradkv = cute.make_rmem_tensor(tk.partition_shape_C((64, self.d)), Float32)
        gradq.fill(0.0)
        atomic_width: Constexpr[int] = 4 if self.d >= 128 else 2
        pair = cute.make_rmem_tensor(atomic_width, Float32)
        coords = tq.partition_C(cute.make_identity_tensor((128, 64)))
        qcoords = td.partition_C(cute.make_identity_tensor((128, self.d)))
        kvcoords = tk.partition_C(cute.make_identity_tensor((64, self.d)))
        atomic_values = rowcol(gradkv)
        atomic_coords = rowcol(kvcoords)
        saved_lse = cute.make_rmem_tensor_like(scores, Float32)
        saved_delta = cute.make_rmem_tensor_like(scores, Float32)
        lc = rowcol(saved_lse)
        dc = rowcol(saved_delta)
        multiple = cute.make_rmem_tensor(cute.size(lc.shape[0]), cl.Boolean)
        cc = rowcol(coords)
        for r in cl.range_constexpr(cute.size(lc.shape[0])):
            rr, _ = cc[r, 0]
            row, head, valid = query_coords(rr, n, gqa, self.g, self.h)
            lv, dv = Float32(0), Float32(0)
            has_multiple = False
            if valid:
                lv = LSE[row, head]
                dv = Delta[row, head]
                has_multiple = (
                    R[index_dtype(row), R.shape[1] - 3] * self.ratio
                    + R[index_dtype(row), R.shape[1] - 1]
                    > 1
                )
            lc[r, None].fill(lv)
            dc[r, None].fill(dv)
            multiple[r] = has_multiple
        tail: Constexpr[int] = cute.ceil_div(self.g * (self.ratio - 1), 64) * 64
        count = C[group]
        for phase in cl.range_constexpr(2):
            phase_start = 0 if phase == 0 else tail
            phase_end = tail if phase == 0 else tail + count * self.ratio
            if phase_start < phase_end:
                self.prefetch(
                    K,
                    V,
                    R,
                    S,
                    M,
                    count,
                    group,
                    kh,
                    phase_start,
                    tail,
                    phase,
                    sk,
                    sv,
                    positions,
                    membership,
                    int64_index_cast,
                )
            for begin in cl.range(
                0 if phase == 0 else tail,
                tail if phase == 0 else tail + count * self.ratio,
                64,
            ):
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
                cute.arch.fence_proxy("async.shared", space="cta")
                kb = tq.make_fragment_B(tq.partition_B(sk))
                vb = tq.make_fragment_B(tq.partition_B(sv))
                dkb = td.make_fragment_B(td.partition_B(transpose(sk)))
                mma(qk, scores, qa, kb, True)
                mma(qk, dp, ga, vb, True, False)
                score_rows = rowcol(scores)
                peaks = cute.make_rmem_tensor(cute.size(lc.shape[0]), Int32)
                for r in cl.range_constexpr(cute.size(lc.shape[0])):
                    rr, _ = cc[r, 0]
                    _, _, valid = query_coords(rr, n, gqa, self.g, self.h)
                    bit = M.element_type(1) << ((rr // self.h) % M.element_type.width)
                    peak = Int32(-1)
                    for c in cl.range_constexpr(cute.size(lc.shape[1])):
                        _, col = cc[r, c]
                        selected = route_lookup(
                            membership, col, phase == 1, self.ratio, 64
                        )
                        active = valid & ((selected & bit) != 0)
                        logit = score_rows[r, c] * scale
                        shifted = Float32(
                            cl.select_(active, logit - lc[r, c], -Float32.inf)
                        )
                        prob = cute.math.exp(shifted, fastmath=True)
                        sp[rr, col] = BFloat16(prob)
                        score_rows[r, c] = prob
                        peak = Int32(
                            cl.select_(active & (logit == lc[r, c]), col, peak)
                        )
                    peaks[r] = peak
                wg.wait_group(0)
                dp_rows = rowcol(dp)
                for r in cl.range_constexpr(cute.size(lc.shape[0])):
                    for c in cl.range_constexpr(cute.size(lc.shape[1])):
                        rr, col = cc[r, c]
                        deriv = Float32(0)
                        # A singleton softmax is constant, including under mixed-precision reductions.
                        if multiple[r]:
                            deriv = (
                                score_rows[r, c] * (dp_rows[r, c] - dc[r, c]) * scale
                            )
                        ss[rr, col] = BFloat16(deriv)
                    # A rounded probability of one can still have a nonzero
                    # derivative. Center V before the dot product to avoid
                    # cancellation between differently rounded dP and delta.
                    peak = peaks[r]
                    if multiple[r] and peak >= 0:
                        rr, _ = cc[r, 0]
                        row, head, _ = query_coords(rr, n, gqa, self.g, self.h)
                        centered = Float32(0)
                        for d in cl.range(self.d, unroll=4):
                            diff = Float32(sv[peak, d]) - Out[index_dtype(row), head, d]
                            centered += Float32(sg[rr, d]) * diff
                        ss[rr, peak] = BFloat16(centered * scale)
                cute.arch.sync_threads()
                cute.arch.fence_proxy("async.shared", space="cta")
                mma(dqmma, gradq, da, dkb, False, False)
                mma(kv, gradkv, ska, qkb, True, False)
                # dQ is the last reader of K. Both warpgroups must finish it
                # before the next gather, which can run concurrently with dK.
                wg.wait_group(1)
                cute.arch.sync_threads()
                if begin + 64 < phase_end:
                    self.prefetch(
                        K,
                        V,
                        R,
                        S,
                        M,
                        count,
                        group,
                        kh,
                        begin + 64,
                        tail,
                        phase,
                        sk,
                        sv,
                        np,
                        nm,
                        int64_index_cast,
                    )
                wg.wait_group(0)
                for grad in cl.range_constexpr(2):
                    if cl.const_expr(grad == 0):
                        target = DK
                    else:
                        mma(kv, gradkv, pka, gkb, True)
                        target = DV
                    for r in cl.range_constexpr(cute.size(atomic_values.shape[0])):
                        rr, _ = atomic_coords[r, 0]
                        pos = route_lookup(positions, rr, phase == 1, self.ratio, 64)
                        if cl.const_expr(
                            phase == 1 and 64 % self.ratio == 0 and self.ratio > 1
                        ):
                            pos += rr % self.ratio
                        if pos >= 0:
                            for c in cl.range_constexpr(
                                cute.size(atomic_values.shape[1]) // atomic_width
                            ):
                                _, dd = atomic_coords[r, atomic_width * c]
                                for item in cl.range_constexpr(atomic_width):
                                    pair[item] = atomic_values[
                                        r, atomic_width * c + item
                                    ]
                                if cl.const_expr(self.d >= 128):
                                    # WGMMA owns pairs eight features apart; swap bits 1/3 for float4 atomics.
                                    dd = (dd & ~10) | ((dd & 2) << 2) | ((dd & 8) >> 2)
                                    # Group updates for the same head in contiguous storage.
                                    # Finalization restores [tokens, heads, D].
                                    offset = (
                                        index_dtype(kh) * target.shape[0] + pos
                                    ) * self.d + dd
                                else:
                                    offset = target.layout((index_dtype(pos), kh, dd))
                                cute.arch.atomic_add(
                                    target.iterator + offset,
                                    pair.load().ir_value(),
                                    sem="relaxed",
                                    scope="gpu",
                                )
                cute.arch.sync_threads()
                positions.store(np.load())
                membership.store(nm.load())
        for i in cl.range_constexpr(cute.size(gradq)):
            rr, dd = qcoords[i]
            row, head, valid = query_coords(rr, n, gqa, self.g, self.h)
            if valid:
                DQ[index_dtype(row), head, dd] = BFloat16(gradq[i])
