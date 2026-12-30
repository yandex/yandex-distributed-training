# fmt: off

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from cuda.bindings import driver as cuda  # type: ignore[import-untyped]

if TYPE_CHECKING:
    from collections.abc import Sequence

_MAX_PEERS = 8
_MATRIX_NDIM = 2


def _check(result: tuple[object, ...], operation: str) -> None:
    status = result[0]
    if status == cuda.CUresult.CUDA_SUCCESS:
        return
    _, error_name = cuda.cuGetErrorName(status)
    _, error_description = cuda.cuGetErrorString(status)
    raise RuntimeError(f"{operation} failed: {error_name.decode()} ({error_description.decode()})")


def _stream(device: torch.device) -> cuda.CUstream:
    return cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)


def _write_operation(address: int, epoch: int) -> cuda.CUstreamBatchMemOpParams:
    operation = cuda.CUstreamBatchMemOpParams()
    operation.writeValue.operation = cuda.CUstreamBatchMemOpType.CU_STREAM_MEM_OP_WRITE_VALUE_64
    operation.writeValue.address = cuda.CUdeviceptr(address)
    operation.writeValue.value64 = epoch
    operation.writeValue.flags = cuda.CUstreamWriteValue_flags.CU_STREAM_WRITE_VALUE_DEFAULT
    return operation


def _wait_operation(address: int, epoch: int) -> cuda.CUstreamBatchMemOpParams:
    operation = cuda.CUstreamBatchMemOpParams()
    operation.waitValue.operation = cuda.CUstreamBatchMemOpType.CU_STREAM_MEM_OP_WAIT_VALUE_64
    operation.waitValue.address = cuda.CUdeviceptr(address)
    operation.waitValue.value64 = epoch
    operation.waitValue.flags = cuda.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ
    return operation


def _validate_signal(signal: torch.Tensor, signal_ptrs: Sequence[int]) -> None:
    if not signal.is_cuda or signal.dtype != torch.int64 or signal.numel() != 1:
        raise ValueError("signal must be a one-element CUDA int64 tensor")
    if not signal_ptrs or len(signal_ptrs) > _MAX_PEERS:
        raise ValueError("signal_ptrs must contain between one and eight pointers")
    if any(pointer == 0 for pointer in signal_ptrs):
        raise ValueError("signal_ptrs contains a null pointer")


def copy_to_symmetric_inboxes(
    source_data: torch.Tensor,
    source_scale: torch.Tensor,
    inbox_data_ptrs: Sequence[int],
    inbox_scale_ptrs: Sequence[int],
    source_rank: int,
    world_size: int,
) -> None:
    if (
        not source_data.is_cuda
        or not source_data.is_contiguous()
        or source_data.dtype != torch.float8_e4m3fn
        or source_data.ndim != _MATRIX_NDIM
    ):
        raise ValueError("source_data must be a contiguous CUDA float8_e4m3fn matrix")
    if (
        not source_scale.is_cuda
        or not source_scale.is_contiguous()
        or source_scale.dtype != torch.float32
        or source_scale.ndim != _MATRIX_NDIM
        or source_scale.shape[0] != source_data.shape[0]
    ):
        raise ValueError("source_scale must be a contiguous CUDA float32 matrix with one row " "per source token")
    if not 0 <= source_rank < world_size:
        raise ValueError("source_rank must be in [0, world_size)")
    if len(inbox_data_ptrs) != world_size or len(inbox_scale_ptrs) != world_size:
        raise ValueError("inbox pointer lists must contain one pointer per rank")

    data_bytes = source_data.numel() * source_data.element_size()
    scale_bytes = source_scale.numel() * source_scale.element_size()
    data_offset = source_rank * data_bytes
    scale_offset = source_rank * scale_bytes
    destinations: list[cuda.CUdeviceptr] = []
    sources: list[cuda.CUdeviceptr] = []
    sizes: list[int] = []

    # Match YCCL's ordering: in each round every source targets a different
    # destination, avoiding a thundering herd on the lowest-numbered peer.
    for offset in range(1, world_size):
        destination = (source_rank + offset) % world_size
        data_pointer = inbox_data_ptrs[destination]
        scale_pointer = inbox_scale_ptrs[destination]
        if data_pointer == 0 or scale_pointer == 0:
            raise ValueError("inbox pointer lists contain a null pointer")
        destinations.extend(
            (
                cuda.CUdeviceptr(data_pointer + data_offset),
                cuda.CUdeviceptr(scale_pointer + scale_offset),
            )
        )
        sources.extend(
            (
                cuda.CUdeviceptr(source_data.data_ptr()),
                cuda.CUdeviceptr(source_scale.data_ptr()),
            )
        )
        sizes.extend((data_bytes, scale_bytes))

    if not destinations:
        return
    attributes = cuda.CUmemcpyAttributes()
    attributes.srcAccessOrder = cuda.CUmemcpySrcAccessOrder.CU_MEMCPY_SRC_ACCESS_ORDER_STREAM
    attributes.flags = cuda.CUmemcpyFlags.CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE
    with torch.cuda.device(source_data.device):
        _check(
            cuda.cuMemcpyBatchAsync(
                destinations,
                sources,
                sizes,
                len(destinations),
                [attributes],
                [0],
                1,
                _stream(source_data.device),
            ),
            "cuMemcpyBatchAsync",
        )


def sync_peers(
    signal: torch.Tensor,
    signal_ptrs: Sequence[int],
    rank: int,
    epoch: int,
) -> None:
    _validate_signal(signal, signal_ptrs)
    if not 0 <= rank < len(signal_ptrs):
        raise ValueError("rank must index signal_ptrs")
    if epoch <= 0:
        raise ValueError("epoch must be positive")
    operations = [_write_operation(signal.data_ptr(), epoch)]
    operations.extend(_wait_operation(pointer, epoch) for peer, pointer in enumerate(signal_ptrs) if peer != rank)
    with torch.cuda.device(signal.device):
        _check(
            cuda.cuStreamBatchMemOp(_stream(signal.device), len(operations), operations, 0),
            "cuStreamBatchMemOp(pre-fanout)",
        )


def publish_ready(signal: torch.Tensor, epoch: int) -> None:
    _validate_signal(signal, (signal.data_ptr(),))
    if epoch <= 0:
        raise ValueError("epoch must be positive")
    operations = [_write_operation(signal.data_ptr(), epoch)]
    with torch.cuda.device(signal.device):
        _check(
            cuda.cuStreamBatchMemOp(_stream(signal.device), 1, operations, 0),
            "cuStreamBatchMemOp(publish)",
        )


def wait_ready(
    signal: torch.Tensor,
    signal_ptrs: Sequence[int],
    epoch: int,
) -> None:
    _validate_signal(signal, signal_ptrs)
    if epoch <= 0:
        raise ValueError("epoch must be positive")
    operations = [_wait_operation(pointer, epoch) for pointer in signal_ptrs]
    with torch.cuda.device(signal.device):
        _check(
            cuda.cuStreamBatchMemOp(_stream(signal.device), len(operations), operations, 0),
            "cuStreamBatchMemOp(completion)",
        )
