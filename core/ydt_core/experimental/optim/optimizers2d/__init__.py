"""2D matrix optimizer infrastructure (shared markers, hooks, matrix kernels)."""

from . import utils
from .base_config import Optimizer2DConfigBase
from .muon.utils import (
    adjust_lr_for_2d_matrix_optimizer,
    adjust_lr_for_muon,
    zeropower_via_newtonschulz5,
    zeropower_via_newtonschulz5_batched,
)
from .param import Optimizer2DParam

__all__ = [
    "Optimizer2DConfigBase",
    "Optimizer2DParam",
    "adjust_lr_for_2d_matrix_optimizer",
    "adjust_lr_for_muon",
    "utils",
    "zeropower_via_newtonschulz5",
    "zeropower_via_newtonschulz5_batched",
]
