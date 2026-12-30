import itertools
import json
from collections.abc import Generator, Iterable, Iterator

import attrs
import torchdata.nodes as tn

from ydt_core.data.dataset.source import JsonLinesFile, Source
from ydt_core.data.item import YDT_INDEX_KEY, Item
from ydt_core.resources import open_text

from ._base import SingleSourceReaderConfigProtocol, encode


class SlicedIterable[T](Iterable[T]):
    def __init__(self, iterable: Iterable[T], start: int, stop: int, step: int = 1):
        self.iterable = iterable
        self.start = start
        self.stop = stop
        self.step = step

    def __iter__(self) -> Iterator[T]:
        return itertools.islice(iter(self.iterable), self.start, self.stop, self.step)


class JsonLinesIterable(Iterable[Item]):
    def __init__(self, source: JsonLinesFile):
        self.source = source

    def __iter__(self) -> Generator[Item, None, None]:
        with open_text(self.source.file) as f:
            for index, line in enumerate(f):
                yield {
                    YDT_INDEX_KEY: index,
                    **{key: encode(value) for key, value in json.loads(line).items()},
                }


@attrs.define(slots=False)
class JsonLinesReaderConfig(SingleSourceReaderConfigProtocol):
    def build_source_reader_node(
        self, source: Source, *, rank: int | None = None, world_size: int | None = None
    ) -> tn.IterableWrapper[Item]:
        assert isinstance(source, JsonLinesFile)
        return tn.IterableWrapper(
            SlicedIterable(
                JsonLinesIterable(source),
                start=rank if rank is not None else 0,
                stop=len(source),
                step=world_size if world_size is not None else 1,
            )
        )
