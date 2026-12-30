from collections.abc import Callable, Sequence
from dataclasses import replace

import attrs
import torch

from ydt_core.data.mappers import MapperConfigProtocol, MapperProtocol
from ydt_core.data.vlm.sample import VLMSample


def multimodal_position_indices(
    sequence_length: int,
    adapter_merge_size: int,
    image_grid_thw: torch.Tensor,
    image_token_ranges: Sequence[tuple[int, int]],
) -> torch.Tensor:
    """Build per-sample MRoPE positions from normalized image boundaries."""
    positions = torch.empty(sequence_length, 3, dtype=torch.long)
    previous_end = 0
    next_position = 0
    for (start, length), grid in zip(image_token_ranges, image_grid_thw, strict=True):
        text_length = start - previous_end
        positions[previous_end:start] = torch.arange(
            next_position, next_position + text_length
        )[:, None]
        next_position += text_length
        t, h, w = grid.tolist()
        image_positions = torch.cartesian_prod(
            torch.arange(t),
            torch.arange(h // adapter_merge_size),
            torch.arange(w // adapter_merge_size),
        )
        assert image_positions.size(0) == length
        positions[start : start + length] = image_positions + next_position
        next_position += max(h, w) // adapter_merge_size
        previous_end = start + length
    positions[previous_end:] = torch.arange(
        next_position, next_position + sequence_length - previous_end
    )[:, None]
    return positions


@attrs.define(slots=False)
class VLMPositionEncodingConfig[SampleT: VLMSample](
    MapperConfigProtocol[SampleT, SampleT]
):
    use_multimodal_encoding: bool = True

    def build_map_fn(self) -> Callable[[SampleT], SampleT]:
        return VLMPositionEncodingMapper(self)


class VLMPositionEncodingMapper[SampleT: VLMSample](MapperProtocol[SampleT, SampleT]):
    def __init__(self, config: VLMPositionEncodingConfig[SampleT]):
        self.config = config

    def __call__(self, sample: SampleT) -> SampleT:
        if self.config.use_multimodal_encoding:
            positions = multimodal_position_indices(
                sample.size,
                sample.adapter_merge_size,
                sample.image_grid_thw,
                sample.image_token_ranges,
            ).to(sample.input_ids.device)
        else:
            positions = torch.arange(sample.size, device=sample.input_ids.device)
        return replace(sample, position_indices=positions)
