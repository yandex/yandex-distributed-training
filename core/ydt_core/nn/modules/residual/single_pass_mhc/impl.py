from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.nn import functional

from .kernels import autocast, predictor
from .kernels import mhc as tilelang_mhc

if TYPE_CHECKING:
    from ._common import MHCConfigBase


class TorchMHCImpl:
    def __init__(self, dim: int, config: MHCConfigBase) -> None:
        self.dim = dim
        self.config = config

    @autocast(device_type="cuda", enabled=False)
    def project(self, streams: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if streams.shape[-2:] != (self.config.num_streams, self.dim):
            raise ValueError(
                "mHC residual stream shape does not match its configuration"
            )
        flattened = streams.flatten(-2).float()
        return functional.linear(flattened, weight.float()) * torch.rsqrt(
            flattened.square().mean(-1, keepdim=True) + self.config.norm_eps
        )

    def regular_project(
        self, streams: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        return self.project(streams, weight)

    def split_mixes(
        self, mixes: torch.Tensor, scale: torch.Tensor, base: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n, eps = self.config.num_streams, self.config.hc_eps
        pre = torch.sigmoid(mixes[..., :n] * scale[0] + base[:n]) + eps
        post = 2 * torch.sigmoid(mixes[..., n : 2 * n] * scale[1] + base[n : 2 * n])
        combination = torch.unflatten(
            mixes[..., 2 * n :] * scale[2] + base[2 * n :], -1, (n, n)
        )
        combination = combination.softmax(-1) + eps
        combination = combination / (combination.sum(-2, keepdim=True) + eps)
        for _ in range(self.config.sinkhorn_iters - 1):
            combination = combination / (combination.sum(-1, keepdim=True) + eps)
            combination = combination / (combination.sum(-2, keepdim=True) + eps)
        return pre, post, combination

    @staticmethod
    def collapse(streams: torch.Tensor, coefficients: torch.Tensor) -> torch.Tensor:
        return (streams.float() * coefficients.unsqueeze(-1)).sum(-2).to(streams.dtype)

    @staticmethod
    def post(
        streams: torch.Tensor,
        x: torch.Tensor,
        post: torch.Tensor,
        combination: torch.Tensor,
    ) -> torch.Tensor:
        # combination[source, destination]; transposing it changes the architecture.
        mixed = (combination.unsqueeze(-1) * streams.float().unsqueeze(-2)).sum(-3)
        return (mixed + post.unsqueeze(-1) * x.float().unsqueeze(-2)).to(x.dtype)

    def head_mix(
        self, mixes: torch.Tensor, scale: torch.Tensor, base: torch.Tensor
    ) -> torch.Tensor:
        return torch.sigmoid(mixes * scale + base) + self.config.hc_eps

    @autocast(device_type="cuda", enabled=False)
    def read(
        self,
        streams: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pre, post, combination = self.split_mixes(
            self.project(streams, weight), scale.float(), base.float()
        )
        return self.collapse(streams, pre), post, combination


class TileLangMHCImpl(TorchMHCImpl):
    def __init__(self, dim: int, config: MHCConfigBase) -> None:
        super().__init__(dim, config)
        if config.num_streams not in (2, 4, 8) or dim % 128:
            raise ValueError(
                "TileLang mHC requires 2, 4, or 8 streams and hidden size divisible by 128"
            )
        self._regular_project = super().regular_project
        self._read = super().read
        if config.num_streams in (2, 4):
            self._regular_project = self._tilelang_project
            self._read = self._tilelang_read

    def regular_project(
        self, streams: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        return self._regular_project(streams, weight)

    @autocast(device_type="cuda", enabled=False)
    def _tilelang_project(
        self, streams: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        return predictor.project(
            streams,
            weight,
            self.config.norm_eps,
            fallback=lambda value: self.project(value, weight),
        )

    def split_mixes(
        self, mixes: torch.Tensor, scale: torch.Tensor, base: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return tilelang_mhc.split_mixes(
            mixes, scale, base, self.config.hc_eps, self.config.sinkhorn_iters
        )

    @staticmethod
    def collapse(streams: torch.Tensor, coefficients: torch.Tensor) -> torch.Tensor:
        return tilelang_mhc.collapse(streams, coefficients)

    @staticmethod
    def post(
        streams: torch.Tensor,
        x: torch.Tensor,
        post: torch.Tensor,
        combination: torch.Tensor,
    ) -> torch.Tensor:
        return tilelang_mhc.post(streams, x, post, combination)

    def head_mix(
        self, mixes: torch.Tensor, scale: torch.Tensor, base: torch.Tensor
    ) -> torch.Tensor:
        return tilelang_mhc.head_mix(mixes, scale, base, self.config.hc_eps)

    def read(
        self,
        streams: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._read(streams, weight, scale, base)

    def _tilelang_read(
        self,
        streams: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return predictor.read(
            streams,
            weight,
            scale,
            base,
            self.config.norm_eps,
            self.config.hc_eps,
            self.config.sinkhorn_iters,
            fallback=lambda value: super(TileLangMHCImpl, self).read(
                value, weight, scale, base
            ),
        )
