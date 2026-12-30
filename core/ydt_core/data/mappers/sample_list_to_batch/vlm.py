from collections.abc import Callable
from functools import partial

import attrs

from ydt_core.data.mappers import MapperConfigProtocol
from ydt_core.data.vlm.batch import VLMBatch
from ydt_core.data.vlm.sample import VLMSample


@attrs.define(slots=False)
class VLMSampleListToVLMBatchMapperConfig(
    MapperConfigProtocol[list[VLMSample], VLMBatch]
):
    """Map a list of VLM samples to a VLM batch."""

    vision_balancing: bool = attrs.field(default=False, init=False)
    """Runtime flag configured from trainer optimizations."""

    def set_vision_balancing(self, enabled: bool) -> None:
        self.vision_balancing = enabled

    def build_map_fn(self) -> Callable[[list[VLMSample]], VLMBatch]:
        return partial(
            VLMBatch.from_list_of_samples,
            vision_balancing=self.vision_balancing,
        )
