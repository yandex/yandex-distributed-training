import cattrs
from cattrs.strategies import configure_tagged_union

from .by_number_of_samples import BatcherByNumberOfSamplesConfig
from .by_total_size_of_samples import BatcherByTotalSizeOfSamplesConfig
from .by_total_size_of_samples_with_split import (
    BatcherByTotalSizeOfSamplesWithSplitConfig,
)

type BatcherConfig = (
    BatcherByNumberOfSamplesConfig
    | BatcherByTotalSizeOfSamplesConfig
    | BatcherByTotalSizeOfSamplesWithSplitConfig
)

configure_tagged_union(
    BatcherConfig,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
)


__all__ = ["BatcherConfig"]
