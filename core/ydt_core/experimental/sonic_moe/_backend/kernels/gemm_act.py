# Copyright (c) 2025, Wentao Guo, Tri Dao.
# Modified by YANDEX LLC.
# ruff: noqa
# mypy: ignore-errors
# fmt: off

from __future__ import annotations
from ..primitives import tensor_ops as _tensor_ops
import math
from typing import NamedTuple, Tuple, Optional, Callable
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Int32, Float32, const_expr
from cutlass._mlir.dialects import arith, llvm
from cutlass.cutlass_dsl import T
from ..primitives.dsl import mlir_namedtuple
from ..primitives.epi_composable import ComposableEpiMixin
from ..primitives.epi_ops import (
    ColVecLoad,
    EpiOp,
    RowVecLoad,
    Scalar,
    TileStore,
    _get_lane_warp_layouts,
)
from ..primitives.epi_utils import assume_stride_divisibility
from .gemm_sm90 import GemmSm90
from ..primitives.epi_default import GemmDefaultEpiMixin
from ..primitives import layout_utils as layout_utils
from ..primitives import copy_utils as copy_utils
from ..primitives.layout_utils import permute_gated_Cregs_b16
from ..primitives.rounding import (
    RoundingMode,
    convert_f32_to_bf16_sr,
    epilogue_aux_out_sr_seed,
)


class GemmActMixin(ComposableEpiMixin):
    _epi_ops = (
        Scalar("alpha"),
        Scalar("beta"),
        Scalar("sr_seed", dtype=Int32),
        RowVecLoad("mRowVecBroadcast"),
        ColVecLoad("mColVecBroadcast"),
        TileStore("mAuxOut"),
    )
    _extra_param_fields = (("act_fn", cutlass.Constexpr, None),)

    @mlir_namedtuple
    class EpilogueArguments(NamedTuple):
        mAuxOut: cute.Tensor
        act_fn: cutlass.Constexpr[Optional[Callable]] = None
        alpha: Optional[Float32 | cute.Tensor] = None
        beta: Optional[Float32 | cute.Tensor] = None
        mRowVecBroadcast: Optional[cute.Tensor] = None
        mColVecBroadcast: Optional[cute.Tensor] = None
        rounding_mode: cutlass.Constexpr[int] = RoundingMode.RN
        sr_seed: Optional[Int32 | cute.Tensor] = None

    def epi_to_underlying_arguments(self, args: EpilogueArguments, *, loc=None, ip=None):
        self.rounding_mode = args.rounding_mode
        self.aux_out_dtype = args.mAuxOut.element_type
        self.aux_out_layout = cutlass.utils.LayoutEnum.from_tensor(args.mAuxOut)
        self.cta_tile_shape_aux_out_mn = self.cta_tile_shape_mnk[:2]
        d = self._epi_ops_to_params_dict(args)
        d["act_fn"] = args.act_fn
        for key in ("mRowVecBroadcast", "mColVecBroadcast"):
            if key in self.concat_layout and key in d:
                d[key] = layout_utils.concat_to_interleave(d[key], 1)
        return self.EpilogueParams(**d)

    def epi_make_aux_out_copy_atom_r2s(self, params, tiled_copy_t2r):
        """Build the register-to-shared copy atom used by aux outputs."""
        if self.arch == 100:
            return sm100_utils.get_smem_store_op(
                self.aux_out_layout, self.aux_out_dtype, self.acc_dtype, tiled_copy_t2r
            )
        else:
            return copy_utils.get_smem_store_atom(
                self.aux_out_dtype,
                transpose=self.aux_out_layout != cutlass.utils.LayoutEnum.ROW_MAJOR,
                major_mode_size=cute.size(params.epi_tile_mAuxOut, mode=[1]) // self.atom_layout_mnk[1],
            )

    def epi_make_aux_out_tiled_copy_r2s(self, params, tiled_copy_r2s, tiled_copy_t2r):
        """Build the register-to-shared tiled copy used by aux outputs."""
        copy_atom_aux_out_r2s = self.epi_make_aux_out_copy_atom_r2s(params, tiled_copy_t2r)
        return cute.make_tiled_copy_S(copy_atom_aux_out_r2s, tiled_copy_r2s)

    def epi_setup_aux_out(
        self,
        params,
        epi_smem_tensors,
        tiled_copy_r2s,
        tiled_copy_t2r,
        tile_coord_mnkl,
        varlen_manager,
        tidx,
    ):
        """Setup aux output TMA copies and partitions before the epilogue loop.

        Returns an empty tuple when mAuxOut wasn't supplied so the framework
        skips the aux-out path.
        """
        if getattr(params, "mAuxOut", None) is None:
            return ()
        sAuxOut = epi_smem_tensors["mAuxOut"]
        tiled_copy_aux_out_r2s = self.epi_make_aux_out_tiled_copy_r2s(params, tiled_copy_r2s, tiled_copy_t2r)
        tRS_sAuxOut = tiled_copy_aux_out_r2s.get_slice(tidx).partition_D(sAuxOut)
        batch_idx = tile_coord_mnkl[3]
        copy_aux_out, _, _ = self.epilog_gmem_copy_and_partition(
            params.tma_atom_mAuxOut,
            varlen_manager.offset_batch_epi(params.mAuxOut, batch_idx),
            self.cta_tile_shape_aux_out_mn,
            params.epi_tile_mAuxOut,
            sAuxOut,
            tile_coord_mnkl,
        )
        return ((tiled_copy_aux_out_r2s, tRS_sAuxOut, copy_aux_out),)

    @cute.jit
    def epi_convert_aux_out(
        self,
        output_idx: cutlass.Constexpr[int],
        tRS_rAuxOut,
        sr_seed,
        tidx,
        tile_coord_mnkl,
        num_prev_subtiles,
        epi_idx,
    ):
        """Convert aux output from acc_dtype to aux_out_dtype. Override for custom postprocessing."""
        if const_expr(
            self.rounding_mode == RoundingMode.RS
            and tRS_rAuxOut.element_type == cutlass.Float32
            and (self.aux_out_dtype == cutlass.BFloat16)
        ):
            from cutlass.cute.tensor import TensorSSA

            seed = epilogue_aux_out_sr_seed(sr_seed, tile_coord_mnkl, num_prev_subtiles + epi_idx)
            tRS_rAuxOut_out = cute.make_rmem_tensor_like(tRS_rAuxOut, self.aux_out_dtype)
            src_vec = tRS_rAuxOut.load()
            raw_vec = convert_f32_to_bf16_sr(src_vec, seed, tidx)
            tRS_rAuxOut_out.store(TensorSSA(raw_vec, src_vec.shape, self.aux_out_dtype))
        else:
            tRS_rAuxOut_out = _tensor_ops.to(tRS_rAuxOut, self.aux_out_dtype)
        return tRS_rAuxOut_out

    @cute.jit
    def epi_visit_subtile(
        self,
        params,
        epi_loop_tensors: Tuple[cute.Tensor, ...],
        tRS_rD: cute.Tensor,
        tRS_rC: Optional[cute.Tensor] = None,
    ) -> Tuple[cute.Tensor, ...]:
        GemmDefaultEpiMixin.epi_visit_subtile(self, params, epi_loop_tensors, tRS_rD, tRS_rC)
        if const_expr(params.act_fn is not None):
            tRS_rAuxOut = cute.make_rmem_tensor(tRS_rD.layout.shape, self.acc_dtype)
            vectorize = const_expr(self.arch == 100)
            for i in cutlass.range(cute.size(tRS_rAuxOut), unroll_full=True, vectorize=vectorize):
                tRS_rAuxOut[i] = params.act_fn(tRS_rD[i])
        else:
            tRS_rAuxOut = tRS_rD
        return (tRS_rAuxOut,)


class GemmActSm90(GemmActMixin, GemmSm90):
    pass


def _gated_epi_tile_fn(gemm, epi_tile):
    """Halve the N dimension of the epi_tile for gated postact."""
    if isinstance(epi_tile[1], cute.Layout):
        return (epi_tile[0], cute.recast_layout(2, 1, epi_tile[1]))
    return (epi_tile[0], epi_tile[1] // 2)


class GemmGatedMixin(GemmActMixin):
    _epi_ops = (
        Scalar("alpha"),
        Scalar("beta"),
        Scalar("sr_seed", dtype=Int32),
        RowVecLoad("mRowVecBroadcast"),
        ColVecLoad("mColVecBroadcast"),
        TileStore("mAuxOut", epi_tile_fn=_gated_epi_tile_fn),
    )

    def epi_to_underlying_arguments(
        self, args: GemmActMixin.EpilogueArguments, *, loc=None, ip=None
    ) -> GemmActMixin.EpilogueParams:
        assert args.mAuxOut.element_type.width == 16, "GemmGated only supports 16bit postact for now"
        assert self.d_layout is None or self.d_layout.is_n_major_c()
        assert cutlass.utils.LayoutEnum.from_tensor(args.mAuxOut).is_n_major_c()
        if self.arch == 90:
            assert self.cta_tile_shape_mnk[1] % 32 == 0, "GemmGatedSm90 requires tileN to be divisible by 32"
        self.rounding_mode = args.rounding_mode
        self.aux_out_dtype = args.mAuxOut.element_type
        self.aux_out_layout = cutlass.utils.LayoutEnum.from_tensor(args.mAuxOut)
        self.cta_tile_shape_aux_out_mn = (
            self.cta_tile_shape_mnk[0],
            self.cta_tile_shape_mnk[1] // 2,
        )
        d = self._epi_ops_to_params_dict(args)
        d["act_fn"] = args.act_fn
        for key in ("mRowVecBroadcast", "mColVecBroadcast"):
            if key in self.concat_layout and key in d:
                d[key] = layout_utils.concat_to_interleave(d[key], 1)
        return self.EpilogueParams(**d)

    @cute.jit
    def epi_visit_subtile(
        self,
        params: GemmActMixin.EpilogueParams,
        epi_loop_tensors: Tuple[cute.Tensor, ...],
        tRS_rD: cute.Tensor,
        tRS_rC: Optional[cute.Tensor] = None,
    ) -> Tuple[cute.Tensor, ...]:
        GemmDefaultEpiMixin.epi_visit_subtile(self, params, epi_loop_tensors, tRS_rD, tRS_rC)
        tRS_rAuxOut_layout = cute.recast_layout(2, 1, tRS_rD.layout)
        tRS_rAuxOut = cute.make_rmem_tensor(tRS_rAuxOut_layout.shape, self.acc_dtype)
        tRS_rD_pair = cute.flat_divide(tRS_rD, cute.make_layout(2))
        tRS_rGate = _tensor_ops.getitem(tRS_rD_pair, (0, ...))
        tRS_rUp = _tensor_ops.getitem(tRS_rD_pair, (1, ...))
        vectorize = const_expr(self.arch == 100)
        for i in cutlass.range(cute.size(tRS_rAuxOut), unroll_full=True, vectorize=vectorize):
            tRS_rAuxOut[i] = params.act_fn(tRS_rGate[i], tRS_rUp[i])
        return (tRS_rAuxOut,)

    @cute.jit
    def epi_convert_aux_out(
        self,
        output_idx: cutlass.Constexpr[int],
        tRS_rAuxOut,
        sr_seed,
        tidx,
        tile_coord_mnkl,
        num_prev_subtiles,
        epi_idx,
    ):
        tRS_rAuxOut_out = GemmActMixin.epi_convert_aux_out(
            self,
            output_idx,
            tRS_rAuxOut,
            sr_seed,
            tidx,
            tile_coord_mnkl,
            num_prev_subtiles,
            epi_idx,
        )
        if const_expr(self.arch in (90, 120)):
            permute_gated_Cregs_b16(tRS_rAuxOut_out)
        return tRS_rAuxOut_out


class GemmGatedSm90(GemmGatedMixin, GemmSm90):
    pass


class _PostactScaleStore(EpiOp):
    def param_fields(self):
        return [(self.name, object, None)]

    def to_params(self, gemm, args):
        return {self.name: assume_stride_divisibility(getattr(args, self.name))}

    @cute.jit
    def begin(self, gemm, param, smem_tensor, ctx):
        del smem_tensor
        amax_preact = ctx.partition_for_epilogue_fn(
            cute.make_rmem_tensor(cute.make_layout((ctx.tile_M, ctx.tile_N), stride=(1, 0)), Float32)
        )
        coords_preact = ctx.partition_for_epilogue_fn(cute.make_identity_tensor((ctx.tile_M, ctx.tile_N)))
        lane_layout_mn, warp_layout_mn = _get_lane_warp_layouts(ctx.tiled_copy_r2s, reference_src=True)
        lanes_in_n = cute.size(lane_layout_mn, mode=[1])
        assert lanes_in_n == 1 << int(math.log2(lanes_in_n))
        assert cute.size(warp_layout_mn[1]) == 1
        return (
            amax_preact,
            coords_preact,
            param,
            ctx.tile_coord_mnkl,
            ctx.varlen_manager,
            lanes_in_n,
        )

    @cute.jit
    def begin_loop(self, gemm, state, epi_coord):
        del gemm
        amax, coords, param, tile_coord, varlen_manager, lanes_in_n = state
        amax_cur = amax[None, None, None, epi_coord[0], epi_coord[1]]
        coords_cur = coords[None, None, None, epi_coord[0], epi_coord[1]]
        cute.filter_zeros(amax_cur).fill(0.0)
        return (amax_cur, coords_cur, param, tile_coord, varlen_manager, lanes_in_n)


class GemmGatedPostactQuantMixin(GemmGatedMixin):
    _epi_ops = GemmGatedMixin._epi_ops + (_PostactScaleStore("mScaleOut"),)

    @mlir_namedtuple
    class EpilogueArguments(NamedTuple):
        mAuxOut: cute.Tensor
        mScaleOut: cute.Tensor
        act_fn: cutlass.Constexpr[Optional[Callable]] = None
        alpha: Optional[Float32 | cute.Tensor] = None
        beta: Optional[Float32 | cute.Tensor] = None
        mRowVecBroadcast: Optional[cute.Tensor] = None
        mColVecBroadcast: Optional[cute.Tensor] = None
        rounding_mode: cutlass.Constexpr[int] = RoundingMode.RN
        sr_seed: Optional[Int32 | cute.Tensor] = None

    def epi_to_underlying_arguments(self, args: EpilogueArguments, *, loc=None, ip=None):
        assert args.mAuxOut.element_type.width == 8
        assert self.cta_tile_shape_mnk[1] == 256
        assert cute.size(self.epi_tile[1]) == 256
        assert self.d_layout is None or self.d_layout.is_n_major_c()
        assert cutlass.utils.LayoutEnum.from_tensor(args.mAuxOut).is_n_major_c()
        self.rounding_mode = args.rounding_mode
        self.aux_out_dtype = args.mAuxOut.element_type
        self.aux_out_layout = cutlass.utils.LayoutEnum.from_tensor(args.mAuxOut)
        self.cta_tile_shape_aux_out_mn = (
            self.cta_tile_shape_mnk[0],
            self.cta_tile_shape_mnk[1] // 2,
        )
        d = self._epi_ops_to_params_dict(args)
        d["act_fn"] = args.act_fn
        for key in ("mRowVecBroadcast", "mColVecBroadcast"):
            if key in self.concat_layout and key in d:
                d[key] = layout_utils.concat_to_interleave(d[key], 1)
        return self.EpilogueParams(**d)

    @cute.jit
    def epi_visit_subtile(
        self,
        params,
        epi_loop_tensors,
        tRS_rD: cute.Tensor,
        tRS_rC: Optional[cute.Tensor] = None,
    ) -> Tuple[cute.Tensor, ...]:
        GemmDefaultEpiMixin.epi_visit_subtile(self, params, epi_loop_tensors, tRS_rD, tRS_rC)
        tRS_rPostact_layout = cute.recast_layout(2, 1, tRS_rD.layout)
        tRS_rPostact = cute.make_rmem_tensor(tRS_rPostact_layout.shape, self.acc_dtype)
        tRS_rD_pair = cute.flat_divide(tRS_rD, cute.make_layout(2))
        tRS_rGate = _tensor_ops.getitem(tRS_rD_pair, (0, ...))
        tRS_rUp = _tensor_ops.getitem(tRS_rD_pair, (1, ...))
        for i in cutlass.range(cute.size(tRS_rPostact), unroll_full=True):
            tRS_rPostact[i] = params.act_fn(tRS_rGate[i], tRS_rUp[i])
        tRS_rPostact_bf16 = _tensor_ops.to(tRS_rPostact, cutlass.BFloat16)
        tRS_rPostact = _tensor_ops.to(tRS_rPostact_bf16, self.acc_dtype)
        amax, coords, scale_out, tile_coord, varlen_manager, lanes_in_n = epi_loop_tensors["mScaleOut"]
        amax_pair = cute.flat_divide(amax, cute.make_layout(2))
        amax_gate = _tensor_ops.getitem(amax_pair, (0, ...))
        for i in cutlass.range(cute.size(tRS_rPostact), unroll_full=True):
            value = abs(tRS_rPostact[i])
            amax_gate[i] = cute.arch.fmax(amax_gate[i], value)
        amax_filtered = cute.filter_zeros(amax)
        if const_expr(lanes_in_n > 1):
            for i in cutlass.range(cute.size(amax_filtered), unroll_full=True):
                amax_filtered[i] = cute.arch.warp_reduction(
                    amax_filtered[i], cute.arch.fmax, threads_in_group=lanes_in_n
                )
        coords_gate = _tensor_ops.getitem(cute.flat_divide(coords, cute.make_layout(2)), (0, ...))
        amax_m = layout_utils.convert_layout_zero_stride(amax_gate, amax_gate.layout)[None, 0]
        coords_m = layout_utils.convert_layout_zero_stride(coords_gate, amax_gate.layout)[None, 0]
        batch_idx = tile_coord[3]
        limit_m = min(
            varlen_manager.len_m(batch_idx) - tile_coord[0] * self.cta_tile_shape_mnk[0],
            self.cta_tile_shape_mnk[0],
        )
        m_scale = cute.domain_offset(
            (varlen_manager.params.cu_seqlens_m[batch_idx],),
            scale_out[None, tile_coord[1]],
        )
        g_scale = cute.local_tile(m_scale, (self.cta_tile_shape_mnk[0],), (tile_coord[0],))
        lane_leader = cute.arch.lane_idx() % lanes_in_n == 0
        if lane_leader:
            for m in cutlass.range(cute.size(coords_m, mode=[0]), unroll_full=True):
                row = coords_m[m][0]
                if row < limit_m:
                    value = cute.arch.fmax(amax_m[m], Float32(1e-05))
                    qscale = Float32(448.0) / value
                    scale_bits = llvm.bitcast(T.i32(), qscale) & 4286578688
                    qscale = arith.bitcast(T.f32(), scale_bits)
                    g_scale[row] = Float32(1.0) / qscale
        for i in cutlass.range(cute.size(tRS_rPostact), unroll_full=True):
            value = cute.arch.fmax(amax_gate[i], Float32(1e-05))
            qscale = Float32(448.0) / value
            scale_bits = llvm.bitcast(T.i32(), qscale) & 4286578688
            qscale = arith.bitcast(T.f32(), scale_bits)
            tRS_rPostact[i] *= qscale
        tRS_rPostact_bf16 = _tensor_ops.to(tRS_rPostact, cutlass.BFloat16)
        permute_gated_Cregs_b16(tRS_rPostact_bf16)
        tRS_rPostact = _tensor_ops.to(tRS_rPostact_bf16, self.acc_dtype)
        return (tRS_rPostact,)

    @cute.jit
    def epi_convert_aux_out(
        self,
        output_idx: cutlass.Constexpr[int],
        tRS_rAuxOut,
        sr_seed,
        tidx,
        tile_coord_mnkl,
        num_prev_subtiles,
        epi_idx,
    ):
        del output_idx, sr_seed, tidx, tile_coord_mnkl, num_prev_subtiles, epi_idx
        return _tensor_ops.to(tRS_rAuxOut, self.aux_out_dtype)


class GemmGatedPostactQuantSm90(GemmGatedPostactQuantMixin, GemmSm90):
    _prefer_epi_registers = True
    _epi_stage_override = 1
