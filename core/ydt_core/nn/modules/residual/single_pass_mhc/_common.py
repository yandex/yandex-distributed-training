from __future__ import annotations

from typing import ClassVar

import attrs
import torch

from ydt_core.compile import CompileConfig, CompiledModuleBase
from ydt_core.hf_format import HFFormat

from .impl import TorchMHCImpl
from .kernels import autocast


@attrs.define(frozen=True, slots=True)
class MHCConfigBase:
    type: ClassVar[str]

    num_streams: int = attrs.field(default=4, validator=attrs.validators.gt(1))
    norm_eps: float = attrs.field(default=1e-20, validator=attrs.validators.gt(0))
    hc_eps: float = attrs.field(default=1e-6, validator=attrs.validators.gt(0))
    sinkhorn_iters: int = attrs.field(default=20, validator=attrs.validators.gt(0))
    initializer_std: float = attrs.field(default=0.02, validator=attrs.validators.gt(0))

    def validate_dim(self, dim: int) -> None:
        if dim <= 0:
            raise ValueError("mHC requires a positive hidden size")

    def validate_index(self, index: int | None) -> None:
        if index is None or index < 0:
            raise ValueError(
                f"{self.type} requires an explicit non-negative sublayer index"
            )


def expand_streams(x: torch.Tensor, num_streams: int) -> torch.Tensor:
    return x.unsqueeze(-2).expand(*x.shape[:-1], num_streams, x.shape[-1]).contiguous()


class MHCModule(CompiledModuleBase[CompileConfig]):
    def __init__(self, dim: int, config: MHCConfigBase) -> None:
        super().__init__()
        config.validate_dim(dim)
        self.config = config
        self.dim = dim
        self.impl = TorchMHCImpl(dim, config)


class MHCCoefficients(MHCModule):
    hf_prefix: ClassVar[str] = ""

    def __init__(self, dim: int, config: MHCConfigBase, *, head: bool = False):
        super().__init__(dim, config)
        width = (
            config.num_streams
            if head
            else config.num_streams * (config.num_streams + 2)
        )
        self.fn = torch.nn.Parameter(torch.empty(width, config.num_streams * dim))
        self.base = torch.nn.Parameter(torch.empty(width))
        self.scale = torch.nn.Parameter(torch.empty(1 if head else 3))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        torch.nn.init.normal_(self.fn, std=self.config.initializer_std)
        torch.nn.init.zeros_(self.base)
        torch.nn.init.constant_(self.scale, 0.01)

    def project(self, streams: torch.Tensor) -> torch.Tensor:
        return self.impl.project(streams, self.fn)

    def predict_mixes(
        self, streams: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._mix_from_projection(self.project(streams))

    @autocast(device_type="cuda", enabled=False)
    def _mix_from_projection(
        self, mixes: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        scale, base = self.scale.float(), self.base.float()
        return self.impl.split_mixes(mixes, scale, base)

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, torch.Tensor]:
        return {
            key: state_dict[self.hf_prefix + key]
            for key in ("fn", "base", "scale")
            if self.hf_prefix + key in state_dict
        }

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, torch.Tensor]:
        return {
            self.hf_prefix + key: state_dict[key]
            for key in ("fn", "base", "scale")
            if key in state_dict
        }

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> tuple[str, ...]:
        return tuple(self.hf_prefix + key for key in ("fn", "base", "scale"))

    def hf_fqn_to_shard_dim_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        return dict.fromkeys(self.hf_fqns(hf_format=hf_format), 0)
