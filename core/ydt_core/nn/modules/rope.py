import logging
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Self, TypeVar

import attrs
import cattrs
import torch
import tyro
from cattrs.strategies import configure_tagged_union

from ydt_core.compile import CompileConfig, CompiledModuleBase
from ydt_core.logging import log_once

from . import ModuleBase, ModuleConfigBase
from .rope_impl import TorchVisionRoPEImpl, VisionRoPEImplBase

if TYPE_CHECKING:
    from .pixtral_rope import PixtralRotaryEmbedding


def _check_cache[CacheT](cache: CacheT | None) -> CacheT:
    if cache is None:
        raise RuntimeError(
            "Rotary cache is not initialized. Call warm_up_buffers or run an "
            "eager forward before compiled forward."
        )
    return cache


RoPEModuleT_co = TypeVar("RoPEModuleT_co", bound="RoPE", covariant=True)


@attrs.define(slots=False)
class RoPEConfigBase(
    ModuleConfigBase[RoPEModuleT_co],
    Generic[RoPEModuleT_co],  # noqa: UP046
):
    dim: int = tyro.MISSING
    theta: float = 10000.0
    interleaved: bool = False
    partial_rotary_factor: float = 1.0

    @property
    def rotary_dim(self) -> int:
        return int(self.dim * self.partial_rotary_factor)

    def __attrs_post_init__(self) -> None:
        if self.dim is tyro.MISSING or self.partial_rotary_factor is tyro.MISSING:
            return

        if not (0 < self.partial_rotary_factor <= 1):
            raise ValueError(
                f"partial_rotary_factor={self.partial_rotary_factor} must be in (0, 1]"
            )

        if not (0 < self.rotary_dim <= self.dim):
            raise ValueError(
                f"rotary_dim={self.rotary_dim} must be in (0, dim={self.dim}]"
            )

        if self.rotary_dim % 2 != 0:
            raise ValueError(f"rotary_dim={self.rotary_dim} must be even")


@attrs.define(slots=False)
class RoPEConfig(RoPEConfigBase["RoPE"]):
    type: ClassVar = "RoPE"

    def build_module(self) -> "RoPE":
        return RoPE(self)


class RoPE(CompiledModuleBase[CompileConfig], ModuleBase):
    @attrs.define(slots=False)
    class Cache:
        cos: torch.Tensor
        sin: torch.Tensor

    _freqs_cis_cache: ClassVar[dict[tuple[Any, ...], Cache]] = {}

    def __init__(self, config: RoPEConfigBase[Self]):
        super().__init__()
        self.config = config
        self._rope_cache: RoPE.Cache | None = None

    @classmethod
    def clear_cache(cls) -> None:
        RoPE._freqs_cis_cache.clear()

    def warm_up_buffers(self, *, max_position_idx: int | None = None) -> None:
        if max_position_idx is None:
            return
        self.maybe_extend_freq_cis(max_position_idx)

    def _apply(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        recurse: bool = True,
    ) -> Self:
        previous_cache = self._rope_cache

        super()._apply(fn, recurse=recurse)  # type: ignore[no-untyped-call]

        if previous_cache is not None:
            new_device = fn(torch.empty(0, device=previous_cache.cos.device)).device
            if previous_cache.cos.device != new_device:
                self.maybe_extend_freq_cis(
                    max_position_idx=len(previous_cache.cos) - 1,
                    device=new_device,
                )

        return self

    def compute_freqs_cis(
        self, max_position_idx: int, device: torch.device | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the frequency tensor for complex exponentials (cis) with given dimensions.

        Returns:
            torch.Tensor: Precomputed frequency tensor with complex exponentials.
        """
        rotary_dim = self.config.rotary_dim
        freqs = 1.0 / (
            self.config.theta
            ** (
                torch.arange(0, rotary_dim, 2, device=device, dtype=torch.float32)[
                    : (rotary_dim // 2)
                ]
                / rotary_dim
            )
        )
        t = torch.arange(max_position_idx + 1, device=device, dtype=torch.float32)
        freqs = torch.outer(t, freqs)
        cos, sin = freqs.cos(), freqs.sin()
        return cos, sin

    @property
    def cos(self) -> torch.Tensor:
        return _check_cache(self._rope_cache).cos

    @property
    def sin(self) -> torch.Tensor:
        return _check_cache(self._rope_cache).sin

    def _freqs_cache_key(self, device: torch.device) -> tuple[Any, ...]:
        """Cache key identifying the computed frequencies.

        Subclasses whose frequencies depend on more than ``rotary_dim`` and
        ``theta`` must extend this so distinct configs do not share an entry.
        """
        return (self.config.rotary_dim, float(self.config.theta), device)

    @torch.compiler.disable()  # type: ignore[misc, no-untyped-call]
    def maybe_extend_freq_cis(
        self, max_position_idx: int, device: torch.device | None = None
    ) -> None:
        device = torch.get_default_device() if device is None else device
        key = self._freqs_cache_key(device)

        cached = RoPE._freqs_cis_cache.get(key)
        if cached is None:
            cos, sin = self.compute_freqs_cis(max_position_idx, device)
            cached = RoPE.Cache(cos=cos, sin=sin)
            RoPE._freqs_cis_cache[key] = cached
        elif max_position_idx >= min(len(cached.cos), len(cached.sin)):
            cached.cos, cached.sin = self.compute_freqs_cis(max_position_idx, device)

        self._rope_cache = cached

    def forward(
        self,
        xq: torch.Tensor,
        xk: torch.Tensor,
        /,
        *,
        position_indices: torch.Tensor,
        max_position_idx: int,
        kv_position_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert position_indices.dim() == 1 and (
            kv_position_indices is None or kv_position_indices.dim() == 1
        )

        self.maybe_extend_freq_cis(max_position_idx, device=position_indices.device)

        rotary_dim = self.config.rotary_dim
        interleaved = self.config.interleaved
        dim = self.config.dim

        xq_rot = xq[..., :rotary_dim]
        xq_pass = xq[..., rotary_dim:]
        xk_rot = xk[..., :rotary_dim]
        xk_pass = xk[..., rotary_dim:]

        cos = self.cos[position_indices].unsqueeze_(-2).type_as(xq_rot)
        sin = self.sin[position_indices].unsqueeze_(-2).type_as(xq_rot)
        kv_cos = (
            self.cos[kv_position_indices].unsqueeze(-2).type_as(xk_rot)
            if kv_position_indices is not None
            else cos
        )
        kv_sin = (
            self.sin[kv_position_indices].unsqueeze(-2).type_as(xk_rot)
            if kv_position_indices is not None
            else sin
        )

        if not interleaved:
            xq_1, xq_2 = xq_rot.chunk(2, dim=-1)
            xk_1, xk_2 = xk_rot.chunk(2, dim=-1)
        else:
            xq_1, xq_2 = xq_rot[..., ::2], xq_rot[..., 1::2]
            xk_1, xk_2 = xk_rot[..., ::2], xk_rot[..., 1::2]

        xq_out_1, xq_out_2 = (
            xq_1 * cos - xq_2 * sin,
            xq_2 * cos + xq_1 * sin,
        )
        xk_out_1, xk_out_2 = (
            xk_1 * kv_cos - xk_2 * kv_sin,
            xk_2 * kv_cos + xk_1 * kv_sin,
        )
        if not interleaved:
            xq_rotated = torch.cat((xq_out_1, xq_out_2), dim=-1)
            xk_rotated = torch.cat((xk_out_1, xk_out_2), dim=-1)
        else:
            xq_rotated = torch.stack((xq_out_1, xq_out_2), dim=-1).flatten(-2, -1)
            xk_rotated = torch.stack((xk_out_1, xk_out_2), dim=-1).flatten(-2, -1)

        if rotary_dim < dim:
            xq = torch.cat((xq_rotated, xq_pass), dim=-1)
            xk = torch.cat((xk_rotated, xk_pass), dim=-1)
        else:
            xq = xq_rotated
            xk = xk_rotated

        return xq, xk


@attrs.define(slots=False)
class YaRNRoPEConfig(RoPEConfigBase["YaRNRoPE"]):
    type: ClassVar = "YaRN"
    scale_factor: float = 1.0
    original_max_pos_emb: int = tyro.MISSING
    fast_rot_thresh: float = 32.0
    slow_rot_thresh: float = 1.0
    disable_attention_scaling: bool = False
    truncate: bool = True
    hf_compatible: bool = False

    def __attrs_post_init__(self) -> None:
        super().__attrs_post_init__()
        if self.dim is tyro.MISSING:
            return

        if self.partial_rotary_factor != 1.0:
            raise ValueError(
                f"YaRN requires partial_rotary_factor == 1.0, got {self.partial_rotary_factor}"
            )

        if self.original_max_pos_emb is tyro.MISSING:
            return

        if self.scale_factor < 1.0:
            raise ValueError(f"scale_factor={self.scale_factor} must be >= 1.0")
        if self.original_max_pos_emb <= 0:
            raise ValueError(
                f"original_max_pos_emb={self.original_max_pos_emb} must be positive"
            )

    def build_module(self) -> "YaRNRoPE":
        return YaRNRoPE(self)


class YaRNRoPE(RoPE):
    config: YaRNRoPEConfig

    def __init__(self, config: YaRNRoPEConfig):
        super().__init__(config=config)

    def _freqs_cache_key(self, device: torch.device) -> tuple[Any, ...]:
        config = self.config
        return (
            *super()._freqs_cache_key(device),
            type(self),
            config.scale_factor,
            config.original_max_pos_emb,
            config.fast_rot_thresh,
            config.slow_rot_thresh,
            config.disable_attention_scaling,
            config.truncate,
            config.hf_compatible,
        )

    @staticmethod
    def _find_correction_dim(
        num_rotations: float, rotary_dim: int, base: float, original_max_pos_emb: int
    ) -> float:
        return (
            rotary_dim * math.log(original_max_pos_emb / (num_rotations * 2 * math.pi))
        ) / (2 * math.log(base))

    def _find_correction_range(self, rotary_dim: int) -> tuple[float, float]:
        config = self.config
        low = self._find_correction_dim(
            config.fast_rot_thresh,
            rotary_dim,
            config.theta,
            config.original_max_pos_emb,
        )
        high = self._find_correction_dim(
            config.slow_rot_thresh,
            rotary_dim,
            config.theta,
            config.original_max_pos_emb,
        )
        if config.truncate:
            low = math.floor(low)
            high = math.ceil(high)
        upper_bound = rotary_dim - 1 if config.hf_compatible else rotary_dim // 2 - 1
        return max(low, 0), min(high, upper_bound)

    @staticmethod
    def _linear_ramp_mask(
        low: float, high: float, size: int, device: torch.device | None
    ) -> torch.Tensor:
        if low == high:
            high += 0.001
        ramp = (torch.arange(size, device=device, dtype=torch.float32) - low) / (
            high - low
        )
        return ramp.clamp_(0, 1)

    def _mscale(self) -> float:
        config = self.config
        if config.disable_attention_scaling:
            return 1.0
        scale = max(config.scale_factor, 1.0)
        return 0.1 * math.log(scale) + 1.0

    def compute_freqs_cis(
        self, max_position_idx: int, device: torch.device | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        config = self.config
        rotary_dim = config.rotary_dim
        half = rotary_dim // 2

        base_freqs = 1.0 / (
            config.theta
            ** (
                torch.arange(0, rotary_dim, 2, device=device, dtype=torch.float32)[
                    :half
                ]
                / rotary_dim
            )
        )
        interp_freqs = base_freqs / config.scale_factor

        low, high = self._find_correction_range(rotary_dim)
        ramp = self._linear_ramp_mask(low, high, half, device)
        freqs = base_freqs * (1 - ramp) + interp_freqs * ramp

        t = torch.arange(max_position_idx + 1, device=device, dtype=torch.float32)
        angles = torch.outer(t, freqs)
        cos, sin = angles.cos(), angles.sin()

        mscale = self._mscale()
        if mscale != 1.0:
            cos = cos * mscale
            sin = sin * mscale
        return cos, sin


@attrs.define(slots=False)
class MRoPEConfig(RoPEConfigBase["MRoPE"]):
    type: ClassVar = "MRoPE"

    partial_rotary_factor: float = tyro.MISSING
    mrope_section: list[int] = tyro.MISSING
    mrope_interleaved: bool = False
    # Allows strict requirement for position_indices and disables broadcast
    # Useful for VLM scenario, when multimodal model expects multimodal encoding, but user forgets to enable it
    strict: bool = False

    def __attrs_post_init__(self) -> None:
        super().__attrs_post_init__()
        if self.interleaved:
            raise ValueError(
                "interleaved=True is not supported for MRoPE (fix it if necessary)"
            )

        if (
            self.dim is tyro.MISSING
            or self.partial_rotary_factor is tyro.MISSING
            or self.mrope_section is tyro.MISSING
        ):
            return

        if len(self.mrope_section) != 3:  # noqa: PLR2004
            raise ValueError(
                f"Expected exactly 3 MRoPE sections (T/H/W), got {len(self.mrope_section)}"
            )

        if sum(self.mrope_section) != self.rotary_dim // 2:
            raise ValueError(
                f"sum(mrope_section)={sum(self.mrope_section)} must equal rotary_dim // 2={self.rotary_dim // 2}"
            )

    def build_module(self) -> "MRoPE":
        return MRoPE(self)


class MRoPE(RoPE):
    @attrs.define(slots=False)
    class Cache:
        mask_t: torch.Tensor
        mask_h: torch.Tensor

    _mask_cache: ClassVar[dict[tuple[tuple[int, ...], bool, torch.device], Cache]] = {}

    config: MRoPEConfig

    def __init__(self, config: MRoPEConfig):
        super().__init__(config=config)
        self._mrope_cache: MRoPE.Cache | None = None

    @classmethod
    def clear_cache(cls) -> None:
        super().clear_cache()
        MRoPE._mask_cache.clear()

    def warm_up_buffers(self, *, max_position_idx: int | None = None) -> None:
        super().warm_up_buffers(max_position_idx=max_position_idx)
        self.maybe_init_axis_masks()

    def _apply(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        recurse: bool = True,
    ) -> Self:
        previous_cache = self._mrope_cache

        super()._apply(fn, recurse=recurse)

        if previous_cache is not None:
            new_device = fn(torch.empty(0, device=previous_cache.mask_t.device)).device
            if previous_cache.mask_t.device != new_device:
                self.maybe_init_axis_masks(device=new_device)

        return self

    @torch.compiler.disable()  # type: ignore[misc, no-untyped-call]
    def maybe_init_axis_masks(self, device: torch.device | None = None) -> None:
        device = torch.get_default_device() if device is None else device
        key = (
            tuple(self.config.mrope_section),
            self.config.mrope_interleaved,
            device,
        )

        cached = MRoPE._mask_cache.get(key)
        if cached is None:
            section = self.config.mrope_section
            if self.config.mrope_interleaved:
                # https://github.com/huggingface/transformers/blob/6db69b9123b3d9fc447fec2638687970c4c5e4ce/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L157
                t, h, w = section
                axis = torch.zeros(t + h + w, device=device, dtype=torch.long)
                axis[1 : 3 * h : 3] = 1
                axis[2 : 3 * w : 3] = 2
            else:
                axis = torch.repeat_interleave(
                    torch.arange(3, device=device, dtype=torch.long),
                    torch.tensor(section, device=device, dtype=torch.long),
                )
            cached = MRoPE.Cache(mask_t=axis == 0, mask_h=axis == 1)
            MRoPE._mask_cache[key] = cached

        self._mrope_cache = cached

    @staticmethod
    def _get_rotation_tensors(
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        mask_t: torch.Tensor,
        mask_h: torch.Tensor,
        position_indices: torch.Tensor,
        type_as_other: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if position_indices.dim() == 1:
            position_indices = position_indices.unsqueeze(1).expand(-1, 3)

        pos_t, pos_h, pos_w = (
            position_indices[:, 0],
            position_indices[:, 1],
            position_indices[:, 2],
        )
        cos = (
            torch.where(
                mask_t,
                cos_cache[pos_t],
                torch.where(mask_h, cos_cache[pos_h], cos_cache[pos_w]),
            )
            .unsqueeze_(-2)
            .type_as(type_as_other)
        )
        sin = (
            torch.where(
                mask_t,
                sin_cache[pos_t],
                torch.where(mask_h, sin_cache[pos_h], sin_cache[pos_w]),
            )
            .unsqueeze_(-2)
            .type_as(type_as_other)
        )
        return cos, sin

    @property
    def mask_t(self) -> torch.Tensor:
        return _check_cache(self._mrope_cache).mask_t

    @property
    def mask_h(self) -> torch.Tensor:
        return _check_cache(self._mrope_cache).mask_h

    def forward(
        self,
        xq: torch.Tensor,
        xk: torch.Tensor,
        /,
        *,
        position_indices: torch.Tensor,
        max_position_idx: int,
        kv_position_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.config.strict:
            assert position_indices.dim() == 2 and (  # noqa: PLR2004
                kv_position_indices is None or kv_position_indices.dim() == 2  # noqa: PLR2004
            )
            assert position_indices.size(1) == 3 and (  # noqa: PLR2004
                kv_position_indices is None or kv_position_indices.size(1) == 3  # noqa: PLR2004
            )
        elif position_indices.dim() == 1 or (
            kv_position_indices is not None and kv_position_indices.dim() == 1
        ):
            log_once(
                logging.WARNING,
                "You are using 1d position indices in multimodal rotary position embeddings.",
            )

        self.maybe_extend_freq_cis(max_position_idx, device=position_indices.device)
        self.maybe_init_axis_masks(device=position_indices.device)

        rotary_dim = self.config.rotary_dim
        dim = self.config.dim
        mask_t = self.mask_t
        mask_h = self.mask_h
        cos_cache = self.cos
        sin_cache = self.sin

        xq_rot = xq[..., :rotary_dim]
        xq_pass = xq[..., rotary_dim:]
        xk_rot = xk[..., :rotary_dim]
        xk_pass = xk[..., rotary_dim:]

        cos, sin = MRoPE._get_rotation_tensors(
            cos_cache=cos_cache,
            sin_cache=sin_cache,
            mask_t=mask_t,
            mask_h=mask_h,
            position_indices=position_indices,
            type_as_other=xq_rot,
        )

        kv_cos, kv_sin = (
            MRoPE._get_rotation_tensors(
                cos_cache=cos_cache,
                sin_cache=sin_cache,
                mask_t=mask_t,
                mask_h=mask_h,
                position_indices=kv_position_indices,
                type_as_other=xk_rot,
            )
            if kv_position_indices is not None
            else (cos, sin)
        )

        xq_1, xq_2 = xq_rot.chunk(2, dim=-1)
        xk_1, xk_2 = xk_rot.chunk(2, dim=-1)

        xq_out_1, xq_out_2 = (
            xq_1 * cos - xq_2 * sin,
            xq_2 * cos + xq_1 * sin,
        )
        xk_out_1, xk_out_2 = (
            xk_1 * kv_cos - xk_2 * kv_sin,
            xk_2 * kv_cos + xk_1 * kv_sin,
        )

        xq_rotated = torch.cat((xq_out_1, xq_out_2), dim=-1)
        xk_rotated = torch.cat((xk_out_1, xk_out_2), dim=-1)

        if rotary_dim < dim:
            xq = torch.cat((xq_rotated, xq_pass), dim=-1)
            xk = torch.cat((xk_rotated, xk_pass), dim=-1)
        else:
            xq = xq_rotated
            xk = xk_rotated

        return xq, xk


@attrs.define(slots=False)
class VisionRotaryConfig(RoPEConfigBase["VisionRotaryEmbedding"]):
    type: ClassVar = "VisionRotaryEmbedding"
    partial_rotary_factor: float = attrs.field(
        default=1.0, validator=attrs.validators.in_((1.0,))
    )

    def build_module(self) -> "VisionRotaryEmbedding":
        return VisionRotaryEmbedding(self)


class VisionRotaryEmbedding(RoPE):
    config: VisionRotaryConfig

    def __init__(self, config: VisionRotaryConfig):
        super().__init__(config=config)
        self.impl: VisionRoPEImplBase = TorchVisionRoPEImpl()

    def forward(
        self,
        xq: torch.Tensor,
        xk: torch.Tensor,
        /,
        *,
        position_indices: torch.Tensor,
        max_position_idx: int,
        kv_position_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.maybe_extend_freq_cis(max_position_idx, device=position_indices.device)

        return self.impl(
            xq,
            xk,
            cos_cache=self.cos,
            sin_cache=self.sin,
            position_indices=position_indices,
            kv_position_indices=kv_position_indices,
        )


@attrs.define(slots=False)
class PixtralRotaryConfig(RoPEConfigBase["PixtralRotaryEmbedding"]):
    type: ClassVar = "PixtralRotary"

    def build_module(self) -> "PixtralRotaryEmbedding":
        from .pixtral_rope import PixtralRotaryEmbedding  # noqa: PLC0415

        if self.dim % 4 or self.interleaved or self.partial_rotary_factor != 1.0:
            raise ValueError(
                "Pixtral rotary requires a full non-interleaved head divisible by four"
            )
        return PixtralRotaryEmbedding(self)


type RoPEConfigRegistry = (
    RoPEConfig | YaRNRoPEConfig | MRoPEConfig | VisionRotaryConfig | PixtralRotaryConfig
)

configure_tagged_union(
    RoPEConfigRegistry,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
)
