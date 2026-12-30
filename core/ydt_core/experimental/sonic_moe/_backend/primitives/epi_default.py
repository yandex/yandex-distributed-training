# Adapted from QuACK for YDT. See ../licenses/NOTICE.md.
# Copyright (c) 2025, Wentao Guo, Tri Dao.
# ruff: noqa
# mypy: ignore-errors
# fmt: off

from . import tensor_ops as _tensor_ops
from typing import NamedTuple, Optional, Tuple
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Float32, const_expr
from .dsl import mlir_namedtuple
from .epi_composable import ComposableEpiMixin
from .epi_ops import Scalar, RowVecLoad, ColVecLoad
from .rounding import RoundingMode
from . import layout_utils as layout_utils
from . import utils as utils


class GemmDefaultEpiMixin(ComposableEpiMixin):
    _epi_ops = (
        Scalar('alpha'),
        Scalar('beta'),
        Scalar('sr_seed', dtype=Int32),
        RowVecLoad('mRowVecBroadcast'),
        ColVecLoad('mColVecBroadcast'),
    )

    @mlir_namedtuple
    class EpilogueArguments(NamedTuple):
        alpha: Optional[Float32 | cute.Tensor] = None
        beta: Optional[Float32 | cute.Tensor] = None
        mRowVecBroadcast: Optional[cute.Tensor] = None
        mColVecBroadcast: Optional[cute.Tensor] = None
        add_to_output: cutlass.Constexpr[bool] = False
        rounding_mode: cutlass.Constexpr[int] = RoundingMode.RN
        sr_seed: Optional[Int32 | cute.Tensor] = None

    def epi_to_underlying_arguments(self, args, *, loc=None, ip=None):
        self.rounding_mode = args.rounding_mode
        d = self._epi_ops_to_params_dict(args)
        for key in ('mRowVecBroadcast', 'mColVecBroadcast'):
            if key in self.concat_layout and key in d:
                d[key] = layout_utils.concat_to_interleave(d[key], 1)
        return self.EpilogueParams(**d)

    @cute.jit
    def epi_visit_subtile(
        self, params, epi_loop_tensors, tRS_rD: cute.Tensor, tRS_rC: Optional[cute.Tensor] = None
    ) -> Tuple[cute.Tensor, ...]:
        """Return a tuple of register tensors (one per aux output).

        The returned tuple must be the same length as the tuple returned
        from :meth:`epi_setup_aux_out`. The default impl returns ``()`` —
        no aux outputs.
        """
        alpha = epi_loop_tensors.get('alpha')
        beta = epi_loop_tensors.get('beta')
        tDrRowVec = epi_loop_tensors.get('mRowVecBroadcast')
        tDrColVec = epi_loop_tensors.get('mColVecBroadcast')
        rD = tRS_rD.load()
        if const_expr(hasattr(params, 'alpha') and params.alpha is not None):
            alpha = utils.load_scalar_or_pointer(params.alpha)
            rD *= alpha
        if const_expr(tRS_rC is not None):
            if const_expr(not hasattr(params, 'beta') or params.beta is None):
                rD += _tensor_ops.to(tRS_rC.load(), tRS_rD.element_type)
            else:
                beta = utils.load_scalar_or_pointer(params.beta)
                rD += beta * _tensor_ops.to(tRS_rC.load(), tRS_rD.element_type)
        tRS_rD.store(rD)
        if const_expr(tDrRowVec is not None):
            for i in cutlass.range(cute.size(tDrRowVec), unroll_full=True):
                tRS_rD[i] += tDrRowVec[i]
        if const_expr(tDrColVec is not None):
            for i in cutlass.range(cute.size(tDrColVec), unroll_full=True):
                tRS_rD[i] += tDrColVec[i]
        return ()
