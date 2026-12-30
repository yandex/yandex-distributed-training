from collections.abc import Sequence

import torch
import torch.distributed as dist
import yccl
from torch.distributed.fsdp._fully_shard._fsdp_api import AllGather


class YcclAllocMixin:
    def __init__(
        self,
        yccl_handle: yccl.Handle,
        dp_size: int,
        buffer_size: int,
        dtype: torch.dtype | None = None,
    ):
        self.yccl_handle: yccl.Handle = yccl_handle
        self.profile = True
        self.buffer_id = 0
        self.output_buffers: tuple[torch.Tensor, torch.Tensor] = (
            self.yccl_handle.add_all_gather_output_buffer(buffer_size, dtype),
            self.yccl_handle.add_all_gather_output_buffer(buffer_size, dtype),
        )
        self.input_buffers: tuple[torch.Tensor, torch.Tensor] = (
            self.yccl_handle.add_all_gather_input_buffer(buffer_size // dp_size, dtype),
            self.yccl_handle.add_all_gather_input_buffer(buffer_size // dp_size, dtype),
        )
        super().__init__()

    def allocate(
        self,
        size: Sequence[int | torch.SymInt],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        self.buffer_id += 1
        self.buffer_id %= 2
        return self.output_buffers[self.buffer_id].narrow(0, 0, size[0])


class YcclAllGather(YcclAllocMixin, AllGather):
    def __init__(
        self,
        yccl_handle: yccl.Handle,
        dp_size: int,
        buffer_size: int,
        dtype: torch.dtype | None = None,
    ):
        super().__init__(
            yccl_handle=yccl_handle,
            dp_size=dp_size,
            buffer_size=buffer_size,
            dtype=dtype,
        )

    def __call__(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        group: dist.ProcessGroup,
        async_op: bool = False,
    ) -> None:
        numel = input_tensor.numel()
        input_buffer = self.input_buffers[self.buffer_id].narrow(0, 0, numel)
        input_buffer.copy_(input_tensor)
        if self.profile:
            self.yccl_handle.process_profiling_events_on_stream()
        self.yccl_handle.all_gather(
            input_buffer,
            output_tensor,
        )
