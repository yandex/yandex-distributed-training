import operator
from typing import Optional, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

from ._C import Allocator, LightHandle as _LightHandle, Schema, kPackAlignment


def _positive_size(value: int) -> int:
    value = operator.index(value)
    if value <= 0:
        raise RuntimeError("YCCL buffer size must be positive")
    return value


class Handle:
    """Legacy YCCL handle that owns an Allocator and delegates to LightHandle."""

    def __init__(
        self,
        inter_color: int,
        intra_color: int,
        *,
        all_gather_stages: Optional[int] = None,
        all_gather_send_stages: Optional[int] = None,
        pg: Optional["ProcessGroup"] = None,
    ):
        """
        Create a legacy YCCL handle.

        Args:
            inter_color: Color for inter-group (typically for InfiniBand communication)
            intra_color: Color for intra-group (typically for NVLink communication)
            all_gather_stages: Fan out the local row first, then up to ceil(inter_size / all_gather_stages)
                remote rows per stage. Defaults to 1 and is clamped to [1, inter_size].
                Use the same setting on all GPUs in the intra group.
            all_gather_send_stages: Limits outstanding peer sends to ceil(inter_size / count).
                Requests are clamped to [1, inter_size]. None follows all_gather_stages.
            pg: Optional ProcessGroup for frontend communication (if None, uses MPI)
        """
        self._allocator = Allocator()
        self._light_handle = _LightHandle(
            inter_color,
            intra_color,
            allocator=self._allocator,
            all_gather_stages=all_gather_stages,
            all_gather_send_stages=all_gather_send_stages,
            pg=pg,
        )
        self._rs_intermediates = {}

    @property
    def inter_size(self) -> int:
        return self._light_handle.inter_size

    @property
    def intra_size(self) -> int:
        return self._light_handle.intra_size

    def _allocate_typed(self, numel: int, dtype: torch.dtype) -> torch.Tensor:
        numel = _positive_size(numel)
        if not isinstance(dtype, torch.dtype):
            raise TypeError("dtype must be a torch.dtype")
        return self._allocator.allocate(numel * dtype.itemsize).view(dtype)

    def add_all_gather_input_buffer(
        self, numel: int, dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        return self._allocate_typed(numel, torch.bfloat16 if dtype is None else dtype)

    def add_all_gather_output_buffer(
        self, numel: int, dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        result = self._allocate_typed(numel, torch.bfloat16 if dtype is None else dtype)
        self._light_handle.register_for_output(result)
        return result

    def all_gather(self, input_buffer: torch.Tensor, output_buffer: torch.Tensor) -> None:
        return self._light_handle.all_gather(input_buffer, output_buffer)

    def add_reduce_scatter_buffer(self, numel: int) -> torch.Tensor:
        numel = _positive_size(numel)
        world_size = self.inter_size * self.intra_size
        if numel % world_size != 0:
            raise RuntimeError(
                f"Cannot use a buffer of size {numel} which is not divisible by "
                f"inter_size={self.inter_size} * intra_size={self.intra_size}"
            )
        dtype = torch.bfloat16
        chunk_numel = numel // world_size
        chunk_bytes = chunk_numel * dtype.itemsize
        if chunk_bytes % kPackAlignment != 0:
            raise RuntimeError(
                f"The chunk size for one rank is {chunk_numel} "
                f"which is not divisible by {kPackAlignment // dtype.itemsize}"
            )

        result = self._allocate_typed(numel, dtype)
        intermediate = self._allocator.allocate(chunk_bytes * self.inter_size)
        self._light_handle.register_for_output(result)
        self._light_handle.register_for_output(intermediate)
        self._rs_intermediates[result.data_ptr()] = intermediate
        return result

    def reduce_scatter(self, data_buffer: torch.Tensor) -> None:
        try:
            intermediate = self._rs_intermediates[data_buffer.data_ptr()]
        except KeyError:
            raise RuntimeError("The reduce-scatter buffer is not registered") from None
        return self._light_handle.reduce_scatter(data_buffer, intermediate)

    def add_muon_input_buffer(self, bytes: int) -> torch.Tensor:
        return self._allocator.allocate(_positive_size(bytes))

    def add_muon_output_buffer(self, bytes: int) -> torch.Tensor:
        result = self._allocator.allocate(_positive_size(bytes))
        self._light_handle.register_for_output(result)
        return result

    def muon_all_to_all(
        self, input_buffer: torch.Tensor, output_buffer: torch.Tensor, schema: Schema,
    ) -> None:
        return self._light_handle.muon_all_to_all(input_buffer, output_buffer, schema)

    def enable_profiling(self) -> None:
        return self._light_handle.enable_profiling()

    def process_profiling_events(self) -> None:
        return self._light_handle.process_profiling_events()

    def process_profiling_events_on_stream(self) -> None:
        return self._light_handle.process_profiling_events_on_stream()

    def update_runtime_settings(self, settings) -> None:
        """Update settings after previously submitted work has completed."""
        return self._light_handle.update_runtime_settings(settings)

    def get_runtime_settings(self):
        """Return the current runtime settings."""
        return self._light_handle.get_runtime_settings()

    def suspend(self) -> None:
        return self._allocator.suspend()

    def resume(self) -> None:
        return self._allocator.resume()
