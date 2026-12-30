from typing import TYPE_CHECKING, Any, ClassVar, TypedDict

import attrs
import torchdata.nodes as tn
import tyro

from ydt_core.data.sample import Sample

from ._base import BatcherConfigBase

if TYPE_CHECKING:
    from ydt_core.data.sample_cursor import SampleSplitCursor


@attrs.define(slots=False)
class BatcherByTotalSizeOfSamplesWithSplitConfig(BatcherConfigBase):
    type: ClassVar = "ByTotalSizeOfSamplesWithSplit"
    total_sample_size: int = tyro.MISSING
    """Batch size as total size of samples (a.g. batch size in tokens)."""
    max_sample_size: int | None = None
    """Max sample size. If specified samples of size exceeding max_sample_size will be split."""

    def build_node[SampleT: Sample](
        self, node: tn.BaseNode[SampleT]
    ) -> tn.BaseNode[list[SampleT]]:
        return BatcherByTotalSizeOfSamplesWithSplit(node, self)


class _InitialState(TypedDict):
    source: dict[str, Any]
    split_sizes: list[int]


class BatcherByTotalSizeOfSamplesWithSplit[SampleT: Sample](tn.BaseNode[list[SampleT]]):  # type: ignore[misc]
    def __init__(
        self,
        source: tn.BaseNode[SampleT],
        config: BatcherByTotalSizeOfSamplesWithSplitConfig,
    ):
        super().__init__()
        self.source = source
        self.config = config
        self._cursor: SampleSplitCursor[SampleT] | None = None

    def reset(self, initial_state: _InitialState | None = None) -> None:
        super().reset(initial_state)
        self._cursor = None
        if initial_state is not None:
            self.source.reset(initial_state["source"])
            self._split_sizes = initial_state["split_sizes"].copy()
            if self._split_sizes:
                self._cached_state_dict = self.source.state_dict()
                sample: SampleT = next(self.source)
                self._cursor = sample.split_cursor()
                for split_size in self._split_sizes:
                    self._cursor.skip(split_size)
        else:
            self.source.reset()
            self._split_sizes = []

    def next(self) -> list[SampleT]:
        batch: list[SampleT] = []
        total_sample_size = 0
        while total_sample_size < self.config.total_sample_size:
            split_size = self.config.total_sample_size - total_sample_size
            if self.config.max_sample_size is not None:
                split_size = min(split_size, self.config.max_sample_size)
            cursor = self._cursor
            if cursor is None:
                self._cached_state_dict = self.source.state_dict()
                try:
                    sample: SampleT = next(self.source)
                except StopIteration as e:
                    if self.config.drop_last or not batch:
                        raise StopIteration from e
                    break
                if sample.size <= split_size:
                    batch.append(sample)
                    total_sample_size += sample.size
                    continue
                cursor = sample.split_cursor()
            elif cursor.size <= split_size:
                self._split_sizes.clear()
                self._cursor = None
                batch.append(cursor.remainder())
                total_sample_size += cursor.size
                continue
            split = cursor.pop(split_size)
            self._cursor = cursor
            self._split_sizes.append(split_size)
            batch.append(split)
            total_sample_size += split.size
        return batch

    def get_state(self) -> _InitialState:
        return {
            "source": (
                self.source.state_dict()
                if not self._split_sizes
                else self._cached_state_dict
            ),
            "split_sizes": self._split_sizes.copy(),
        }
