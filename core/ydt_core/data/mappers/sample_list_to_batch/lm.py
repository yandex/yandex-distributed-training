from collections.abc import Callable

import attrs

from ydt_core.data.batch import LMBatch
from ydt_core.data.mappers import MapperConfigProtocol
from ydt_core.data.sample import LMSample


def lm_sample_list_to_lm_batch(batch: list[LMSample]) -> LMBatch:
    return LMBatch.from_list_of_samples(batch)


@attrs.define(slots=False)
class LMSampleListToLMBatchMapperConfig(MapperConfigProtocol[list[LMSample], LMBatch]):
    def build_map_fn(self) -> Callable[[list[LMSample]], LMBatch]:
        return lm_sample_list_to_lm_batch


__all__ = [
    "LMSampleListToLMBatchMapperConfig",
]
