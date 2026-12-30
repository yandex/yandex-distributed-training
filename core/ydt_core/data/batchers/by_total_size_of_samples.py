from typing import Any, ClassVar, TypedDict

import attrs
import torchdata.nodes as tn
import tyro

from ydt_core.data.sample import Sample

from ._base import BatcherConfigBase


@attrs.define(slots=False)
class BatcherByTotalSizeOfSamplesConfig(BatcherConfigBase):
    type: ClassVar = "ByTotalSizeOfSamples"
    max_total_sample_size: int = tyro.MISSING
    """Batch size as total size of samples (a.g. batch size in tokens)."""

    def build_node[SampleT: Sample](
        self, node: tn.BaseNode[SampleT]
    ) -> tn.BaseNode[list[SampleT]]:
        return BatcherByTotalSizeOfSamples(node, self)


class _InitialState(TypedDict):
    source: dict[str, Any]


class BatcherByTotalSizeOfSamples[SampleT: Sample](tn.BaseNode[list[SampleT]]):  # type: ignore[misc]
    """Batches samples until their total size exceeds `max_total_sample_size`.

    If the last sample doesn't fit into the batch, it is stored in the `_sample`
    attribute and the previous source node state is saved in the `_cached_state_dict`
    attribute.
    """

    def __init__(
        self,
        source: tn.BaseNode[SampleT],
        config: BatcherByTotalSizeOfSamplesConfig,
    ):
        super().__init__()
        self.source = source
        self.config = config

    def reset(self, initial_state: _InitialState | None = None) -> None:
        super().reset(initial_state)
        self._sample = None
        if initial_state is not None:
            self.source.reset(initial_state["source"])
        else:
            self.source.reset()

    def next(self) -> list[SampleT]:
        batch: list[SampleT] = []
        total_sample_size = 0
        while total_sample_size < self.config.max_total_sample_size:
            if self._sample is None:
                self._cached_state_dict = self.source.state_dict()
                try:
                    self._sample = next(self.source)
                except StopIteration as e:
                    if self.config.drop_last or not batch:
                        raise StopIteration from e
                    break
            assert self._sample is not None
            if (
                total_sample_size + self._sample.size
                <= self.config.max_total_sample_size
            ):
                batch.append(self._sample)
                total_sample_size += self._sample.size
                self._sample = None
            else:
                if self._sample.size > self.config.max_total_sample_size:
                    raise ValueError(
                        f"Encountered a sample with size {self._sample.size}, which is greater"
                        f" than max total sample size {self.config.max_total_sample_size}."
                    )
                break
        return batch

    def get_state(self) -> _InitialState:
        return {
            "source": self.source.state_dict()
            if self._sample is None
            else self._cached_state_dict
        }
