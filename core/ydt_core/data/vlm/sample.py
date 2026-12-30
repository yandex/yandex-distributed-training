# flake8: noqa: F722
from dataclasses import dataclass
from typing import Never

import torch
from jaxtyping import Int

from ydt_core.data.sample import LMSample


@dataclass(frozen=True, kw_only=True)
class VLMSample(LMSample):
    """Text and normalized image patches, independent of the input processor."""

    position_indices: Int[torch.Tensor, " t"] | Int[torch.Tensor, "t 3"]
    """Final ordinary or MRoPE positions, computed after sample transforms."""

    adapter_merge_size: int
    """Spatial merge size used to normalize patches and count image tokens."""

    images: torch.Tensor
    """Real image patches in adapter merge order, shape [n_patches, 3, P, P]."""
    image_grid_thw: torch.Tensor
    """CPU integer grids [n_images, 3], in the same order as the patch groups."""
    image_token_ranges: tuple[tuple[int, int], ...] = ()
    """One (offset, length) per image, indexing placeholders in input_ids."""

    def split_cursor(self) -> Never:
        raise NotImplementedError(
            "VLM samples cannot be split without preserving image boundaries"
        )
