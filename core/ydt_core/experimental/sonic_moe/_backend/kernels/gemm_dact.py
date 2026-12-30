# Copyright (c) 2025-2026, Tri Dao.
# Modified by YANDEX LLC.
# ruff: noqa
# mypy: ignore-errors
# fmt: off

from __future__ import annotations
from ..primitives import tensor_ops as _tensor_ops
from typing import NamedTuple, Optional, Tuple, Callable
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Float32, const_expr
from .gemm_sm90 import GemmSm90
from ..primitives.epi_default import GemmDefaultEpiMixin
from .gemm_act import GemmActMixin
from ..primitives.epi_ops import (
    ColVecLoad,
    ColVecReduce,
    Scalar,
    TileStore,
    colvec_reduce_accumulate,
)
from ..primitives.dsl import mlir_namedtuple
from ..primitives.rounding import RoundingMode
from ..primitives import layout_utils


class GemmDActMixin(GemmActMixin):
    EpilogueArguments = GemmActMixin.EpilogueArguments

    @cute.jit
    def epi_visit_subtile(
        self,
        params,
        epi_loop_tensors: Tuple[cute.Tensor, ...],
        tRS_rD: cute.Tensor,
        tRS_rC: Optional[cute.Tensor] = None,
    ) -> Tuple[cute.Tensor, ...]:
        assert tRS_rC is not None
        GemmDefaultEpiMixin.epi_visit_subtile(self, params, epi_loop_tensors, tRS_rD, tRS_rC=None)
        tRS_rC_acc = _tensor_ops.to(tRS_rC, self.acc_dtype)
        if const_expr(params.act_fn is not None):
            tRS_rAuxOut = cute.make_rmem_tensor(tRS_rD.layout.shape, self.acc_dtype)
            vectorize = const_expr(self.arch == 100)
            for i in cutlass.range(cute.size(tRS_rAuxOut), unroll_full=True, vectorize=vectorize):
                tRS_rD[i], tRS_rAuxOut[i] = params.act_fn(tRS_rC_acc[i], tRS_rD[i])
        else:
            tRS_rAuxOut = tRS_rC_acc
        return (tRS_rAuxOut,)


class GemmDActSm90(GemmDActMixin, GemmSm90):
    pass


class GemmDGatedMixin(GemmActMixin):
    _epi_ops = (
        ColVecLoad("mColVecBroadcast"),
        Scalar("sr_seed", dtype=Int32),
        TileStore("mAuxOut"),
        ColVecReduce("mColVecReduce"),
    )
    _extra_param_fields = (("act_bwd_fn", cutlass.Constexpr, None),)

    @mlir_namedtuple
    class EpilogueArguments(NamedTuple):
        mAuxOut: cute.Tensor
        act_bwd_fn: cutlass.Constexpr[Callable] = None
        mColVecBroadcast: Optional[cute.Tensor] = None
        mColVecReduce: Optional[cute.Tensor] = None
        rounding_mode: cutlass.Constexpr[int] = RoundingMode.RN
        sr_seed: Optional[Int32 | cute.Tensor] = None

    def epi_to_underlying_arguments(self, args: EpilogueArguments, *, loc=None, ip=None):
        assert self.implicit_dtype.width == 16, "GemmDGated only supports 16bit for now"
        assert self.d_dtype.width == 32, "D storage type must be 32 bit"
        assert self.c_dtype.width == 32, "C storage type must be 32 bit"
        self.rounding_mode = args.rounding_mode
        self.aux_out_dtype = args.mAuxOut.element_type
        self.aux_out_layout = cutlass.utils.LayoutEnum.from_tensor(args.mAuxOut)
        self.cta_tile_shape_aux_out_mn = self.cta_tile_shape_mnk[:2]
        d = self._epi_ops_to_params_dict(args)
        d["act_bwd_fn"] = args.act_bwd_fn
        return self.EpilogueParams(**d)

    @cute.jit
    def epi_visit_subtile(
        self,
        params,
        epi_loop_tensors: Tuple[cute.Tensor, ...],
        tRS_rD: cute.Tensor,
        tRS_rC: Optional[cute.Tensor] = None,
    ) -> Tuple[cute.Tensor, ...]:
        tDrColVec = epi_loop_tensors.get("mColVecBroadcast")
        tDrColVecReduce = epi_loop_tensors.get("mColVecReduce")
        assert tRS_rC is not None
        implicit_dtype = self.implicit_dtype
        assert implicit_dtype.width == 16, "GemmDGatedMixin only supports 16bit for now"
        tRS_rXY_f16x2 = cute.recast_tensor(tRS_rC, implicit_dtype)
        tRS_rXY_f32x2 = cute.make_rmem_tensor(tRS_rXY_f16x2.layout, Float32)
        tRS_rXY_f32x2.store(_tensor_ops.to(tRS_rXY_f16x2.load(), Float32))
        tRS_rdXY_f32x2 = cute.make_rmem_tensor_like(tRS_rXY_f32x2, Float32)
        tRS_rOut = cute.make_rmem_tensor_like(tRS_rD, Float32)
        tRS_rD_scaled = cute.make_rmem_tensor_like(tRS_rD)
        if const_expr(tDrColVec is not None):
            if const_expr(self.arch != 100):
                tRS_rD_scaled.store(tRS_rD.load() * _tensor_ops.to(tDrColVec.load(), tRS_rD.element_type))
            else:
                tDrColVec_mn = layout_utils.convert_layout_zero_stride(tDrColVec, tDrColVec.layout)
                tRS_rD_mn = layout_utils.convert_layout_zero_stride(tRS_rD, tDrColVec.layout)
                tRS_rD_scaled_mn = layout_utils.convert_layout_zero_stride(tRS_rD_scaled, tDrColVec.layout)
                for m in cutlass.range(cute.size(tDrColVec_mn, mode=[0]), unroll_full=True):
                    scale = tDrColVec_mn[m, 0]
                    for n in cutlass.range(
                        cute.size(tDrColVec_mn, mode=[1]),
                        unroll_full=True,
                        vectorize=True,
                    ):
                        tRS_rD_scaled_mn[m, n] = tRS_rD_mn[m, n] * scale
        else:
            tRS_rD_scaled.store(tRS_rD.load())
        tRS_rXY_pair = cute.flat_divide(tRS_rXY_f32x2, cute.make_layout(2))
        tRS_rX = _tensor_ops.getitem(tRS_rXY_pair, (0, ...))
        tRS_rY = _tensor_ops.getitem(tRS_rXY_pair, (1, ...))
        tRS_rdXY_pair = cute.flat_divide(tRS_rdXY_f32x2, cute.make_layout(2))
        tRS_rdX = _tensor_ops.getitem(tRS_rdXY_pair, (0, ...))
        tRS_rdY = _tensor_ops.getitem(tRS_rdXY_pair, (1, ...))
        vectorize = const_expr(self.arch == 100)
        for i in cutlass.range(cute.size(tRS_rD), vectorize=vectorize):
            tRS_rdX[i], tRS_rdY[i], tRS_rOut[i] = params.act_bwd_fn(tRS_rX[i], tRS_rY[i], tRS_rD_scaled[i])
        if const_expr(tDrColVecReduce is not None):
            colvec_reduce_accumulate(self, tDrColVecReduce, tRS_rOut, rScale=tRS_rD)
        if const_expr(tDrColVec is not None):
            if const_expr(self.arch != 100):
                tRS_rOut.store(tRS_rOut.load() * _tensor_ops.to(tDrColVec.load(), tRS_rD.element_type))
            else:
                tDrColVec_mn = layout_utils.convert_layout_zero_stride(tDrColVec, tDrColVec.layout)
                tRS_rOut_mn = layout_utils.convert_layout_zero_stride(tRS_rOut, tDrColVec.layout)
                for m in cutlass.range(cute.size(tDrColVec_mn, mode=[0]), unroll_full=True):
                    scale = tDrColVec_mn[m, 0]
                    for n in cutlass.range(
                        cute.size(tDrColVec_mn, mode=[1]),
                        unroll_full=True,
                        vectorize=True,
                    ):
                        tRS_rOut_mn[m, n] = tRS_rOut_mn[m, n] * scale
        tRS_rdXY_f16x2 = cute.make_rmem_tensor(tRS_rdXY_f32x2.layout, implicit_dtype)
        tRS_rdXY_f16x2.store(_tensor_ops.to(tRS_rdXY_f32x2.load(), implicit_dtype))
        tRS_rD.store(cute.recast_tensor(tRS_rdXY_f16x2, Float32).load())
        return (tRS_rOut,)


class GemmDGatedSm90(GemmDGatedMixin, GemmSm90):
    pass
