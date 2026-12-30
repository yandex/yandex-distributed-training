from collections.abc import Sequence

import torch
import torch.distributed as dist
import yccl
from torch.distributed.fsdp._fully_shard._fsdp_api import ReduceScatter, _ReduceOp


class YcclAllocMixin:
    def __init__(self, yccl_handle: yccl.Handle, dp_size: int, buffer_size: int):
        self.yccl_handle: yccl.Handle = yccl_handle
        self.profile = True
        self.buffer_id = 0
        self.dp_size = dp_size
        self.yccl_divider = self.dp_size * 8
        if buffer_size % self.yccl_divider != 0:
            buffer_size = (
                (buffer_size + self.yccl_divider - 1) // self.yccl_divider
            ) * self.yccl_divider
        self.buffers: tuple[torch.Tensor, torch.Tensor] = (
            self.yccl_handle.add_reduce_scatter_buffer(buffer_size),
            self.yccl_handle.add_reduce_scatter_buffer(buffer_size),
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
        return self.buffers[self.buffer_id].narrow(0, 0, size[0])


class YcclReduceScatter(YcclAllocMixin, ReduceScatter):
    def __init__(self, yccl_handle: yccl.Handle, dp_size: int, buffer_size: int):
        super().__init__(
            yccl_handle=yccl_handle, dp_size=dp_size, buffer_size=buffer_size
        )

    def __call__(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        group: dist.ProcessGroup,
        op: _ReduceOp,
        async_op: bool = False,
    ) -> None:
        assert (
            input_tensor.untyped_storage().data_ptr()
            == self.buffers[(self.buffer_id + 1) % 2].untyped_storage().data_ptr()
        )
        numel = input_tensor.numel()
        if numel % self.yccl_divider != 0:
            padded_numel = (
                (numel + self.yccl_divider - 1) // self.yccl_divider
            ) * self.yccl_divider
            pad_per_chunk = (padded_numel - numel) // self.dp_size
            chunk = numel // self.dp_size
            padded_chunk = chunk + pad_per_chunk

            src_buffer = self.buffers[(self.buffer_id + 1) % 2]
            dst_buffer = self.buffers[self.buffer_id]

            src_view = src_buffer.narrow(0, 0, numel).view(self.dp_size, chunk)
            dst_view = dst_buffer.narrow(0, 0, padded_numel).view(
                self.dp_size, padded_chunk
            )

            dst_view.zero_()
            dst_view[:, :chunk].copy_(src_view)

            input_tensor = dst_buffer.narrow(0, 0, padded_numel)
        else:
            padded_numel = numel
        if self.profile:
            self.yccl_handle.process_profiling_events_on_stream()
        self.yccl_handle.reduce_scatter(input_tensor)
        output_shard = input_tensor.narrow(
            0,
            dist.get_rank(group) * padded_numel // self.dp_size,
            output_tensor.numel(),
        )
        torch.div(output_shard, self.dp_size, out=output_tensor)
