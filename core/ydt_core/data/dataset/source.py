import attrs
import datasets
import tyro

from ydt_core.resources import InputFile, open_text
from ydt_core.yt import YTTablePath


@attrs.define(slots=False, frozen=True)
class JsonLinesFile:
    file: InputFile

    @property
    def name(self) -> str:
        return self.file.name

    def __len__(self) -> int:
        with open_text(self.file) as f:
            return len(f.readlines())


@attrs.define(slots=False, frozen=True)
class HFDataset:
    path: str = attrs.field(kw_only=True)
    name_: str | None = None
    split: str = attrs.field(kw_only=True)

    @property
    def name(self) -> str:
        return self.path

    def __len__(self) -> int:
        return len(self.iterable_dataset)

    @property
    def iterable_dataset(self) -> datasets.IterableDataset:
        return datasets.load_dataset(
            path=self.path,
            name=self.name_,
            split=self.split,
            streaming=True,
        )


type Source = YTTablePath | JsonLinesFile | HFDataset


def fill_tag(tag: str, self: "SourceWithWeight") -> str:
    if tag is tyro.MISSING:
        return self.source.name
    return tag


@attrs.define(slots=False)
class SourceWithWeight:
    source: Source
    weight: float = 1.0
    tag: str = attrs.field(
        default=tyro.MISSING,
        converter=attrs.Converter(fill_tag, takes_self=True),  # type: ignore[misc, call-overload]
    )
