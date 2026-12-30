import codecs
import io
from contextlib import AbstractContextManager, nullcontext
from functools import partial
from pathlib import Path
from typing import Annotated, Any, BinaryIO, Literal, Protocol, TextIO, overload

import cattrs
import tyro

from ydt_core.registry import Registry
from ydt_core.yt import YTPath


class FileResource(Protocol):
    @property
    def name(self) -> str: ...
    def exists(self) -> bool: ...
    @overload
    def read_to_stream(
        self, mode: Literal["r"] = "r"
    ) -> AbstractContextManager[codecs.StreamReader]: ...
    @overload
    def read_to_stream(
        self, mode: Literal["rb"]
    ) -> AbstractContextManager[io.BytesIO]: ...
    def read_to_temporary_file(self) -> AbstractContextManager[str]: ...


resource_registry = Registry[type[FileResource]](entry_point_group="ydt.resources")


def _file_types() -> Any:
    resource = resource_registry.default
    return Path | YTPath if resource is None else Path | YTPath | resource


type InputFile = Annotated[
    Path | YTPath | FileResource, tyro.conf.arg(constructor_factory=_file_types)
]


def _resource(file: YTPath | FileResource) -> YTPath | FileResource:
    if file is tyro.constructors.MISSING_NONPROP:
        raise ValueError("Provide an explicit file")
    return file


def open_text(file: InputFile) -> AbstractContextManager[TextIO | codecs.StreamReader]:
    return file.open() if isinstance(file, Path) else _resource(file).read_to_stream()


def open_binary(file: InputFile) -> AbstractContextManager[BinaryIO]:
    return (
        file.open("rb")
        if isinstance(file, Path)
        else _resource(file).read_to_stream("rb")
    )


def local_file(file: InputFile) -> AbstractContextManager[Path | str]:
    return (
        nullcontext(file)
        if isinstance(file, Path)
        else _resource(file).read_to_temporary_file()
    )


def _structure_file(converter: cattrs.Converter, value: Any, _: Any) -> InputFile:
    if isinstance(value, str):
        return Path(value)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a path or resource mapping, got {value!r}")
    if "path" in value:
        return converter.structure(value, YTPath)
    resource = resource_registry.default
    if resource is None:
        raise ValueError("A file resource provider is required for this input")
    return converter.structure(value, resource)


cattrs.global_converter.register_structure_hook_factory(
    lambda t: t is InputFile, lambda _, active: partial(_structure_file, active)
)
cattrs.global_converter.register_unstructure_hook_factory(
    lambda t: t is InputFile, lambda _, active: active.unstructure
)
