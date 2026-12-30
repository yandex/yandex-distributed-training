"""Muon (MomentUm Orthogonalized by Newton-Schulz) optimizer."""

from .computation_backend import ComputationBackend
from .computation_unit import ComputationUnit
from .computation_unit_list import ComputationUnitList
from .config import MuonConfig
from .fast_muon import FastMuon, FastMuonConfig
from .muon import Muon, MuonStepParams
from .utils import (
    adjust_lr_for_2d_matrix_optimizer,
    adjust_lr_for_muon,
    zeropower_via_newtonschulz5,
    zeropower_via_newtonschulz5_batched,
)

__all__ = [
    "ComputationBackend",
    "ComputationUnit",
    "ComputationUnitList",
    "FastMuon",
    "FastMuonConfig",
    "Muon",
    "MuonConfig",
    "MuonStepParams",
    "adjust_lr_for_2d_matrix_optimizer",
    "adjust_lr_for_muon",
    "zeropower_via_newtonschulz5",
    "zeropower_via_newtonschulz5_batched",
]
