from typing import TYPE_CHECKING, Any, TypedDict

import attrs
import torchdata.nodes as tn
import tyro

from ydt_core.data.sample import Sample

if TYPE_CHECKING:
    from ydt_core.data.sample_cursor import SampleSplitCursor


@attrs.define(slots=False)
class SplitterByMaxSizeConfig:
    max_sample_size: int = tyro.MISSING
    """Max sample size. If specified samples of size exceeding max_sample_size will be split."""

    def build_node[SampleT: Sample](
        self, node: tn.BaseNode[SampleT]
    ) -> "SplitterByMaxSize[SampleT]":
        return SplitterByMaxSize(node, self)


class _InitialState(TypedDict):
    source: dict[str, Any]
    split_idx: int


class SplitterByMaxSize[SampleT: Sample](tn.BaseNode[SampleT]):  # type: ignore[misc]
    def __init__(self, source: tn.BaseNode[SampleT], config: SplitterByMaxSizeConfig):
        super().__init__(self)
        self.source = source
        self.config = config
        self._cursor: SampleSplitCursor[SampleT] | None = None

    def reset(self, initial_state: _InitialState | None = None) -> None:
        super().reset(initial_state)
        self._cursor = None
        if initial_state is not None:
            self.source.reset(initial_state["source"])
            self._split_idx = initial_state["split_idx"]
            if self._split_idx > 0:
                self._cached_state_dict = self.source.state_dict()
                sample: SampleT = next(self.source)
                self._cursor = sample.split_cursor()
                for _ in range(self._split_idx):
                    self._cursor.skip(self.config.max_sample_size)
        else:
            self.source.reset()
            self._split_idx = 0

    def next(self) -> SampleT:
        cursor = self._cursor
        if cursor is None:
            self._cached_state_dict = self.source.state_dict()
            sample: SampleT = next(self.source)
            if sample.size <= self.config.max_sample_size:
                return sample
            cursor = sample.split_cursor()
        elif cursor.size <= self.config.max_sample_size:
            self._split_idx = 0
            self._cursor = None
            return cursor.remainder()

        split = cursor.pop(self.config.max_sample_size)
        self._cursor = cursor
        self._split_idx += 1
        return split

    def get_state(self) -> _InitialState:
        return {
            "source": (
                self.source.state_dict()
                if self._split_idx == 0
                else self._cached_state_dict
            ),
            "split_idx": self._split_idx,
        }


type SplitterConfig = SplitterByMaxSizeConfig
