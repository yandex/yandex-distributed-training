import logging
from dataclasses import replace

import attrs
import torch

from ydt_core.data.mappers.sample_to_sample.truncation import (
    TruncationConfig,
    TruncationMapper,
)
from ydt_core.data.vlm.sample import VLMSample

logger = logging.getLogger(__name__)


@attrs.define(slots=False)
class VLMTruncationConfig(TruncationConfig[VLMSample]):
    def build_map_fn(self) -> "VLMTruncationMapper":
        return VLMTruncationMapper(self)


class VLMTruncationMapper(TruncationMapper[VLMSample]):
    def _truncate(self, sample: VLMSample, start: int, stop: int) -> VLMSample:
        for offset, length in sample.image_token_ranges:
            if offset < start < offset + length:
                start = offset + length
            if offset < stop < offset + length:
                stop = offset
        kept = [
            index
            for index, (offset, length) in enumerate(sample.image_token_ranges)
            if start <= offset and offset + length <= stop
        ]
        images = sample.images
        grid = sample.image_grid_thw
        removed = grid.size(0) - len(kept)
        if removed:
            logger.warning("Truncation removed %d image(s)", removed)
            patches = torch.split(images, grid.prod(dim=1).tolist())
            images = (
                torch.cat([patches[index] for index in kept]) if kept else images[:0]
            )
            grid = grid[kept]
        return replace(
            super()._truncate(sample, start, stop),
            images=images,
            image_grid_thw=grid,
            image_token_ranges=tuple(
                (
                    sample.image_token_ranges[index][0] - start,
                    sample.image_token_ranges[index][1],
                )
                for index in kept
            ),
        )
