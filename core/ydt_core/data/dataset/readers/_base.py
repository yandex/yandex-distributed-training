import abc
import itertools
from collections.abc import Iterable, Iterator
from typing import Any, Literal, Protocol, assert_never, runtime_checkable

import attrs
import torchdata.nodes as tn

from ydt_core.data.dataset.source import Source, SourceWithWeight
from ydt_core.data.item import Item
from ydt_core.yt import YTTablePath


@runtime_checkable
class SingleSourceReaderConfigProtocol(Protocol):
    def build_source_reader_node(
        self, source: Source, *, rank: int | None = None, world_size: int | None = None
    ) -> tn.BaseNode[Item]: ...


class ChunkedRange(Iterable[int]):
    def __init__(self, start: int, stop: int, chunk_size: int, chunk_step: int):
        self.start = start
        self.stop = stop
        self.chunk_size = chunk_size
        self.chunk_step = chunk_step

    def __iter__(self) -> Iterator[int]:
        return itertools.chain.from_iterable(
            range(start, min(start + self.chunk_size, self.stop))
            for start in range(self.start, self.stop, self.chunk_step)
        )


type ReaderOrder = Literal["chunked", "uniform", "last"]


@attrs.define(slots=False)
class YTTableReaderConfigBase(abc.ABC, SingleSourceReaderConfigProtocol):
    order: ReaderOrder = "chunked"
    chunk_size: int = 1024

    def build_source_reader_node(
        self, source: Source, *, rank: int | None = None, world_size: int | None = None
    ) -> tn.BaseNode[Item]:
        assert isinstance(source, YTTablePath)
        start_index = source.start_index if source.start_index is not None else 0
        end_index = source.end_index if source.end_index is not None else len(source)
        num_rows = end_index - start_index
        world_size = world_size if world_size is not None else 1
        rank = rank if rank is not None else 0
        if num_rows < world_size:
            raise ValueError(
                f"Source length ({num_rows}) for {source} should be >= then world_size ({world_size})."
            )
        if self.order == "chunked":
            chunk_size = min(
                self.chunk_size,
                (num_rows // (world_size if world_size is not None else 1)),
            )
            index_node = tn.IterableWrapper(
                ChunkedRange(
                    start=start_index + chunk_size * rank,
                    stop=end_index,
                    chunk_size=chunk_size,
                    chunk_step=chunk_size * world_size,
                )
            )
        elif self.order == "uniform":
            num_rows_per_worker = [
                num_rows // world_size + (num_rows % world_size < rank)
                for rank in range(world_size)
            ]
            start_index = start_index + sum(num_rows_per_worker[:rank])
            end_index = start_index + num_rows_per_worker[rank]
            index_node = tn.IterableWrapper(range(start_index, end_index))
        elif self.order == "last":
            num_rows = num_rows // world_size
            index_node = tn.IterableWrapper(
                range(
                    start_index + num_rows * rank,
                    (
                        start_index + num_rows * (rank + 1)
                        if rank < world_size - 1
                        else end_index
                    ),
                )
            )
        else:
            assert_never(self.order)
        return self.build_source_reader_node_from_index_node(index_node, source)

    @abc.abstractmethod
    def build_source_reader_node_from_index_node(
        self, index_node: tn.BaseNode[int], source: Source
    ) -> tn.BaseNode[Item]: ...


@runtime_checkable
class MultiSourceReaderConfigProtocol(Protocol):
    def build_reader_node(
        self,
        sources_with_weights: list[SourceWithWeight],
        rank: int | None = None,
        world_size: int | None = None,
    ) -> tn.BaseNode[Item]: ...


def encode(value: Any) -> Any:
    if isinstance(value, dict):
        return {assert_str(k).encode(): encode(v) for k, v in value.items()}
    elif isinstance(value, list):
        return [encode(v) for v in value]
    elif isinstance(value, str):
        return value.encode()
    else:
        return value


def assert_str(value: Any) -> str:
    assert isinstance(value, str)
    return value
