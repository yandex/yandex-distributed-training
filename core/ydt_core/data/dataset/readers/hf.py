from collections.abc import Iterator
from typing import Any, ClassVar

import attrs
import datasets
import torchdata.nodes as tn
from datasets.distributed import split_dataset_by_node

from ydt_core.data.dataset.source import HFDataset, Source
from ydt_core.data.item import YDT_INDEX_KEY, Item

from ._base import SingleSourceReaderConfigProtocol, encode


@attrs.define(slots=False)
class HFDatasetReaderConfig(SingleSourceReaderConfigProtocol):
    type: ClassVar = "HF"

    def build_source_reader_node(
        self, source: Source, *, rank: int | None = None, world_size: int | None = None
    ) -> "HFDatasetReaderNode":
        assert isinstance(source, HFDataset)
        return HFDatasetReaderNode(source, rank=rank, world_size=world_size)


class HFDatasetReaderNode(tn.BaseNode[Item]):  # type: ignore[misc]
    _iterable_dataset: datasets.IterableDataset
    _iterator: Iterator[dict[str, Any]]

    def __init__(
        self,
        dataset: HFDataset,
        *,
        rank: int | None = None,
        world_size: int | None = None,
    ):
        super().__init__()
        self._dataset = dataset
        self._rank = rank
        self._world_size = world_size
        self.reset()

    def next(self) -> Item:
        return {
            YDT_INDEX_KEY: 0,
            **{key: encode(value) for key, value in next(self._iterator).items()},
        }

    def get_state(self) -> Any:
        return self._iterable_dataset.state_dict()

    def reset(self, initial_state: Any | None = None) -> None:
        super().reset(initial_state)
        if initial_state is not None:
            self._iterable_dataset.load_state_dict(initial_state)
        else:
            self._iterable_dataset = self._dataset.iterable_dataset
            if self._rank is not None and self._world_size is not None:
                self._iterable_dataset = split_dataset_by_node(
                    self._iterable_dataset,
                    rank=self._rank,
                    world_size=self._world_size,
                )
        self._iterator = iter(self._iterable_dataset)
