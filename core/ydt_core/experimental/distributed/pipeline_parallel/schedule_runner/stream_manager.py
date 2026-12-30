from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import cast

import torch

from ydt_core.experimental.distributed.pipeline_parallel.resources import (
    ResourceInput,
    normalize_resources,
)


class StreamManager:
    def __init__(self) -> None:
        self.compute_stream = torch.cuda.default_stream()
        self.resource_to_stream_map = {"GPU": self.compute_stream}
        self.resource_to_stream_map.update(
            (resource, cast("Callable[[], torch.cuda.Stream]", torch.cuda.Stream)())
            for resource in ("NVLinkIn", "NVLinkOut", "InfiniBandIn", "InfiniBandOut")
        )
        self._streams = list(self.resource_to_stream_map.values())

    def get_stream(self, physical_resource: str | None) -> torch.cuda.Stream:
        if physical_resource is None:
            return self.compute_stream
        assert physical_resource in self.resource_to_stream_map, (
            f"Unknown physical resource {physical_resource}"
        )
        return self.resource_to_stream_map[physical_resource]

    def get_streams(self, resources: ResourceInput) -> tuple[torch.cuda.Stream, ...]:
        return tuple(
            dict.fromkeys(
                self.get_stream(resource) for resource in normalize_resources(resources)
            )
        )

    def synchronize_all(self) -> None:
        curr_stream = torch.cuda.current_stream()
        for stream in self._streams:
            curr_stream.wait_stream(stream)


def resolve_streams(
    stream: torch.cuda.Stream | Sequence[torch.cuda.Stream] | None = None,
    streams: Sequence[torch.cuda.Stream] | None = None,
) -> tuple[torch.cuda.Stream, ...]:
    if stream is not None and streams is not None:
        raise ValueError("Specify stream or streams, not both")
    value = streams if streams is not None else stream
    if value is None:
        return (torch.cuda.default_stream(),)
    values = tuple(value) if isinstance(value, Sequence) else (value,)
    if not values:
        raise ValueError("A stage must have at least one stream")
    return tuple(dict.fromkeys(values))


@contextmanager
def stage_streams(streams: Sequence[torch.cuda.Stream]) -> Iterator[None]:
    main, *others = resolve_streams(streams=streams)
    with torch.cuda.stream(main):
        for stream in others:
            main.wait_stream(stream)
        try:
            yield
        finally:
            for stream in others:
                stream.wait_stream(main)
