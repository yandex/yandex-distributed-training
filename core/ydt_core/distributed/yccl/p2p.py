import torch
import yccl


class YcclSend:
    def __init__(
        self,
        yccl_handle: yccl.Handle | yccl.LightHandle,
        buffer_size_bytes: int,
        input_buffer: torch.Tensor | None = None,
        output_buffer: torch.Tensor | None = None,
    ):
        if isinstance(yccl_handle, yccl.LightHandle) and (
            input_buffer is None or output_buffer is None
        ):
            raise ValueError("LightHandle requires explicit input and output buffers")
        self.yccl_handle = yccl_handle
        self.input_buffer: torch.Tensor = (
            input_buffer
            if input_buffer is not None
            else self.yccl_handle.add_muon_input_buffer(bytes=buffer_size_bytes)
        )
        self.output_buffer: torch.Tensor = (
            output_buffer
            if output_buffer is not None
            else self.yccl_handle.add_muon_output_buffer(bytes=1)
        )
        self.event: torch.cuda.Event | None = None

    def __call__(self, tensor: torch.Tensor, dst: int) -> None:
        if self.event is not None:
            torch.cuda.current_stream().wait_event(self.event)
        num_bytes = tensor.numel() * tensor.element_size()
        if num_bytes > self.input_buffer.numel():
            raise RuntimeError(
                f"num_bytes ({num_bytes}) > buffer_size_bytes ({self.input_buffer.numel()})"
            )

        input_buffer = self.input_buffer.narrow(0, 0, num_bytes)
        input_buffer.copy_(tensor.view(torch.uint8).view(num_bytes))

        schema = yccl.Schema(
            sends=[
                yccl.SchemaSend(
                    src_offset=0,
                    num_bytes=num_bytes,
                    dst_rank=dst,
                    dst_offset=0,
                )
            ],
            recv_ranks=[],
        )
        self.yccl_handle.muon_all_to_all(self.input_buffer, self.output_buffer, schema)
        self.yccl_handle.process_profiling_events()
        self.event = torch.cuda.current_stream().record_event()


class YcclRecv:
    def __init__(
        self,
        yccl_handle: yccl.Handle | yccl.LightHandle,
        buffer_size_bytes: int,
        input_buffer: torch.Tensor | None = None,
        output_buffer: torch.Tensor | None = None,
    ):
        if isinstance(yccl_handle, yccl.LightHandle) and (
            input_buffer is None or output_buffer is None
        ):
            raise ValueError("LightHandle requires explicit input and output buffers")
        self.yccl_handle = yccl_handle
        self.input_buffer: torch.Tensor = (
            input_buffer
            if input_buffer is not None
            else self.yccl_handle.add_muon_input_buffer(bytes=1)
        )
        self.output_buffer: torch.Tensor = (
            output_buffer
            if output_buffer is not None
            else self.yccl_handle.add_muon_output_buffer(bytes=buffer_size_bytes)
        )
        self.event: torch.cuda.Event | None = None

    def __call__(self, tensor: torch.Tensor, src: int) -> None:
        if self.event is not None:
            torch.cuda.current_stream().wait_event(self.event)
        num_bytes = tensor.numel() * tensor.element_size()
        if num_bytes > self.output_buffer.numel():
            raise RuntimeError(
                f"num_bytes ({num_bytes}) > buffer_size_bytes ({self.output_buffer.numel()})"
            )

        schema = yccl.Schema(
            sends=[],
            recv_ranks=[src],
        )
        self.yccl_handle.muon_all_to_all(self.input_buffer, self.output_buffer, schema)

        output_buffer = self.output_buffer.narrow(0, 0, num_bytes)
        with torch.no_grad():
            tensor.copy_(output_buffer.view(tensor.dtype).view(tensor.shape))
        self.yccl_handle.process_profiling_events()
        self.event = torch.cuda.current_stream().record_event()
