import cattrs
import torch
from cattrs.strategies import configure_tagged_union

from ._base import (
    FinalResidualRead,
    ResidualConfigBase,
    ResidualRead,
    ResidualWrite,
)
from .attention import (
    AttentionResidualConfig,
    AttentionResidualState,
)
from .gated import GatedResidualConfig
from .mhc import MHCConfig
from .single_pass_mhc import SinglePassMHCConfig, SinglePassMHCState
from .standard import StandardResidualConfig

type ResidualReadInput = torch.Tensor | AttentionResidualState | SinglePassMHCState
type ResidualConfigRegistry = (
    StandardResidualConfig
    | AttentionResidualConfig
    | GatedResidualConfig
    | SinglePassMHCConfig
    | MHCConfig
)

configure_tagged_union(
    ResidualConfigRegistry,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
)

__all__ = [
    "FinalResidualRead",
    "ResidualConfigBase",
    "ResidualConfigRegistry",
    "ResidualRead",
    "ResidualReadInput",
    "ResidualWrite",
]
