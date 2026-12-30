# mypy: disable-error-code="assignment,attr-defined,import-untyped,index,no-any-return,operator,union-attr"
# CuTe specializes tensor ranks and scalar types that its Python annotations leave as unions.
# ruff: noqa: N803, PLR0912, PLR0915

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


@cute.jit
def rowcol(t: cute.Tensor) -> cute.Tensor:
    tensor_layout = t.layout
    return cute.make_tensor(
        t.iterator,
        cute.make_layout(
            (
                (tensor_layout.shape[0][1], tensor_layout.shape[1]),
                (
                    tensor_layout.shape[0][0],
                    tensor_layout.shape[0][2],
                    tensor_layout.shape[2],
                ),
            ),
            stride=(
                (tensor_layout.stride[0][1], tensor_layout.stride[1]),
                (
                    tensor_layout.stride[0][0],
                    tensor_layout.stride[0][2],
                    tensor_layout.stride[2],
                ),
            ),
        ),
    )


@cute.jit
def mma(
    tiled: cute.TiledMma,
    acc: cute.Tensor,
    a: cute.Tensor,
    b: cute.Tensor,
    clear: Constexpr[bool],
    wait: Constexpr[bool] = True,
) -> None:
    wg.fence()
    atom = cute.make_mma_atom(tiled.op)
    atom.set(wg.Field.ACCUMULATE, not clear)
    for k in cl.range_constexpr(cute.size(a.shape[2])):
        cute.gemm(atom, acc, a[None, None, k], b[None, None, k], acc)
        atom.set(wg.Field.ACCUMULATE, True)
    wg.commit_group()
    if cl.const_expr(wait):
        wg.wait_group(0)


@cute.jit
def warp_lookup(
    values: cute.Tensor, index: cl.Int32, count: Constexpr[int]
) -> cl.Numeric:
    result = values.element_type(0)
    for part in cl.range_constexpr(count):
        value = cute.arch.shuffle_sync(values[part], index % 32)
        if index // 32 == part:
            result = value
    return result


@cute.jit
def route_lookup(
    values: cute.Tensor,
    index: cl.Int32,
    grouped: Constexpr[bool],
    ratio: Constexpr[int],
    block: Constexpr[int],
) -> cl.Numeric:
    result = values.element_type(0)
    if cl.const_expr(block % ratio == 0 and ratio > 1):
        if cl.const_expr(grouped):
            result = warp_lookup(values, index // ratio, (block // ratio + 31) // 32)
        else:
            result = warp_lookup(values, index, block // 32)
    else:
        result = warp_lookup(values, index, block // 32)
    return result


class Forward:
    def __init__(
        self, dim: int, ratio: int, group: int, heads: int, *, merge_blocks: int
    ) -> None:
        self.d, self.ratio, self.g, self.h = dim, ratio, group, heads
        self.merge_blocks = merge_blocks
        self.b = 64

    @cute.jit
    def __call__(
        self,
        Q: cute.Tensor,
        K: cute.Tensor,
        V: cute.Tensor,
        R: cute.Tensor,
        S: cute.Tensor,
        M: cute.Tensor,
        C: cute.Tensor,
        Out: cute.Tensor,
        LSE: cute.Tensor,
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
            (1, 1, 1),
            (64, self.b),
        )
        pv = hopper.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            wg.OperandMajorMode.K,  # type: ignore[arg-type]
            wg.OperandMajorMode.MN,  # type: ignore[arg-type]
            Float32,
            (1, 1, 1),
            (64, self.d),
            a_source=wg.OperandSource.RMEM,
        )
        atom = wg.make_smem_layout_atom(
            hopper.get_smem_layout_atom(LayoutEnum.ROW_MAJOR, BFloat16, self.d),
            BFloat16,
        )
        ql = cute.tile_to_shape(atom, (64, self.d), order=(1, 0))
        kl = cute.tile_to_shape(atom, (self.b, self.d), order=(1, 0))
        self.kernel(
            Q, K, V, R, S, M, C, Out, LSE, scale, int64_index_cast, qk, pv, ql, kl
        ).launch(
            grid=attention_grid(Q, K, self.g, self.h),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        Q: cute.Tensor,
        K: cute.Tensor,
        V: cute.Tensor,
        R: cute.Tensor,
        S: cute.Tensor,
        M: cute.Tensor,
        C: cute.Tensor,
        Out: cute.Tensor,
        LSE: cute.Tensor,
        scale: Constexpr[float],
        int64_index_cast: Constexpr[bool],
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        ql: cute.ComposedLayout,
        kl: cute.ComposedLayout,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        index_dtype = cl.Int64 if int64_index_cast else cl.Int32
        group, kh, _ = cute.arch.block_idx()
        alloc = SmemAllocator()
        sq = shared_tile(alloc, ql)
        sk = shared_tile(alloc, kl)
        sv = shared_tile(alloc, kl)
        sb = cute.make_rmem_tensor(self.b // 32, M.element_type)
        spos = cute.make_rmem_tensor(self.b // 32, Int32)
        n = Q.shape[0]
        gqa = Q.shape[1] // K.shape[1]
        topk = R.shape[1] - 3
        load_queries(((Q, sq),), gqa, self.g, self.h, 64, 128, int64_index_cast)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        tq = qk.get_slice(tid)
        tv = pv.get_slice(tid)
        qa = tq.make_fragment_A(tq.partition_A(sq))
        kb = tq.make_fragment_B(tq.partition_B(sk))
        pa = tv.make_fragment_A(tv.partition_shape_A((64, self.b)))
        svt = transpose(sv)
        vb = tv.make_fragment_B(tv.partition_B(svt))
        scores = cute.make_rmem_tensor(tq.partition_shape_C((64, self.b)), Float32)
        acc = cute.make_rmem_tensor(tv.partition_shape_C((64, self.d)), Float32)
        acc.fill(0.0)
        score_coords = tq.partition_C(cute.make_identity_tensor((64, self.b)))
        out_coords = tv.partition_C(cute.make_identity_tensor((64, self.d)))
        sr = rowcol(scores)
        ar = rowcol(acc)
        oc = rowcol(out_coords)
        mx = cute.make_rmem_tensor(cute.size(sr.shape[0]), Float32)
        den = cute.make_rmem_tensor(cute.size(sr.shape[0]), Float32)
        mx.fill(-Float32.inf)
        den.fill(0.0)
        tail: Constexpr[int] = (
            (self.g * (self.ratio - 1) + self.b - 1) // self.b
        ) * self.b
        count = C[group]
        total = tail + count * self.ratio
        for phase in cl.range_constexpr(2):
            for begin in cl.range(
                0 if phase == 0 else tail, tail if phase == 0 else total, self.b
            ):
                for part in cl.range_constexpr(self.b // 32):
                    j = tid % 32 + part * 32
                    offset = j
                    if cl.const_expr(self.b % self.ratio == 0 and self.ratio > 1):
                        if cl.const_expr(phase == 1):
                            offset = j * self.ratio
                    slot = begin + offset
                    pos = Int32(0)
                    bits = M.element_type(0)
                    good = False
                    if cl.const_expr(phase == 0):
                        owner = slot // max(1, self.ratio - 1)
                        rr = group * self.g + owner
                        if owner < self.g and rr < n:
                            off = slot % max(1, self.ratio - 1)
                            good = off < R[index_dtype(rr), topk + 2]
                            pos = R[index_dtype(rr), topk + 1] + off
                            bits = M.element_type(1) << owner
                    else:
                        ii = (slot - tail) // self.ratio
                        if ii < count and offset < self.b:
                            good = True
                            pos = S[index_dtype(group), ii] + (slot - tail) % self.ratio
                            bits = M[index_dtype(group), ii]
                    if not good:
                        bits = M.element_type(0)
                    sb[part] = bits
                    spos[part] = pos
                # QK has released K. Start its gather while PV still reads V.
                for operand in cl.range_constexpr(2):
                    if cl.const_expr(operand == 1):
                        wg.wait_group(0)
                    for i in cl.range_constexpr(self.b * self.d // (128 * 8)):
                        idx = (tid + i * 128) * 8
                        j = idx // self.d
                        dd = idx % self.d
                        pos = route_lookup(spos, j, phase == 1, self.ratio, self.b)
                        if cl.const_expr(self.b % self.ratio == 0 and self.ratio > 1):
                            if cl.const_expr(phase == 1):
                                pos += j % self.ratio
                        good = route_lookup(sb, j, phase == 1, self.ratio, self.b) != 0
                        if cl.const_expr(operand == 0):
                            copy_eight(K, sk, pos, kh, j, dd, good, int64_index_cast)
                        else:
                            copy_eight(V, sv, pos, kh, j, dd, good, int64_index_cast)
                    cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(1)
                cute.arch.sync_threads()
                cute.arch.fence_proxy("async.shared", space="cta")
                mma(qk, scores, qa, kb, True)
                for i in cl.range_constexpr(cute.size(scores)):
                    rr, j = score_coords[i]
                    _, _, valid = query_coords(rr, n, gqa, self.g, self.h)
                    bit = M.element_type(1) << ((rr // self.h) % M.element_type.width)
                    selected = route_lookup(sb, j, phase == 1, self.ratio, self.b)
                    x = scores[i] * scale
                    if not valid or (selected & bit) == 0:
                        x = -Float32.inf
                    scores[i] = x
                for r in cl.range_constexpr(cute.size(sr.shape[0])):
                    vals = sr[r, None].load()
                    new = vals.reduce(cute.ReductionOp.MAX, mx[r], 0)
                    new = cute.arch.warp_reduction_max(new, threads_in_group=4)
                    safe = new
                    if new == -Float32.inf:
                        safe = Float32(0)
                    alpha = cute.math.exp(mx[r] - safe, fastmath=True)
                    probs = cute.math.exp(vals - safe, fastmath=True)
                    local = probs.reduce(cute.ReductionOp.ADD, Float32(0), 0)
                    sm = cute.arch.warp_reduction_sum(local, threads_in_group=4)
                    den[r] = den[r] * alpha + sm
                    mx[r] = new
                    sr[r, None].store(probs)
                    ar[r, None].store(ar[r, None].load() * alpha)
                # WGMMA's register A packs pairs of the accumulator's N/8 mode.
                tensor_layout = scores.layout
                av = cute.make_tensor(
                    scores.iterator,
                    cute.make_layout(
                        (
                            (2, 2, 2),
                            tensor_layout.shape[1],
                            (tensor_layout.shape[0][2] // 2, tensor_layout.shape[2]),
                        ),
                        stride=(
                            (
                                tensor_layout.stride[0][0],
                                tensor_layout.stride[0][1],
                                tensor_layout.stride[0][2],
                            ),
                            tensor_layout.stride[1],
                            (2 * tensor_layout.stride[0][2], tensor_layout.stride[2]),
                        ),
                    ),
                )
                pa.store(av.load().to(BFloat16))
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
                cute.arch.fence_proxy("async.shared", space="cta")
                mma(pv, acc, pa, vb, False, False)
        wg.wait_group(0)
        for r in cl.range_constexpr(cute.size(ar.shape[0])):
            norm = den[r]
            if norm == 0:
                norm = Float32(1)
            ar[r, None].store(ar[r, None].load() * cute.arch.rcp_approx(norm))
        for i in cl.range_constexpr(cute.size(acc)):
            rr, dd = out_coords[i]
            row, head, valid = query_coords(rr, n, gqa, self.g, self.h)
            if valid:
                Out[index_dtype(row), head, dd] = Out.element_type(acc[i])
        for r in cl.range_constexpr(cute.size(ar.shape[0])):
            rr, dd = oc[r, 0]
            row, head, valid = query_coords(rr, n, gqa, self.g, self.h)
            if tid % 4 == 0 and valid:
                lse = Float32(0)
                if den[r] > 0:
                    lse = mx[r] + cute.math.log(den[r], fastmath=True)
                LSE[row, head] = lse
