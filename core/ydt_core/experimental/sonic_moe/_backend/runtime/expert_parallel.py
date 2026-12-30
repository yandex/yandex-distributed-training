# ruff: noqa: TC003, TID252
# mypy: ignore-errors
# fmt: off

"""Sonic FP8 expert-parallel transport, routing, and autograd ownership."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import NamedTuple

import torch
import torch.distributed._symmetric_memory as symm_mem
import triton

from ydt_core.fp8.quantization import dequant, quant

from ..kernels.config import GemmConfig
from ..kernels.ep import (
    _gather_padded_sfa_rowmajor_kernel,
    _pack_route_payload_kernel,
)
from ..kernels.forward import _router_forward
from ..kernels.gemm import gemm
from ..kernels.gemm_blockscaled import (
    mxfp8_gemm_act_sm90,
    mxfp8_gemm_dgated_sm90,
    mxfp8_gemm_gated_tuned_sm90,
    quantize_act,
)
from ..kernels.quant import dqaccum_total_padded_m
from ..kernels.reduction_over_k_gather import (
    token_gather_and_sum_varlen_K_triton,
)
from ..kernels.routing_metadata import (
    build_padded_identity_kernel,
    build_sonic_gather_metadata_kernel,
)
from ..kernels.selective_radix import selective_radix
from ..kernels.triton_kernels import (
    gather_padded_sfa,
)
from ..kernels.ydt_router import topk_softmax_lbl_stats
from .extensions import copy_engine_all_gather
from .extensions.green_context import load_extension as load_green_context_extension
from .fp8_tensor import (
    ACTIVATION_QUANT_SIZE,
    WEIGHT_QUANT_SIZE,
    FP8BlockwiseTensor,
    transpose_weight_qsc,
)
from .routing import SonicRoutingMetadata

_EXPERT_GEMM_CONFIG = GemmConfig(
    tile_m=128,
    tile_n=256,
    cluster_m=2,
    cluster_n=1,
    pingpong=False,
    is_dynamic_persistent=False,
)

_COPY_ENGINE_STREAMS: dict[torch.device, torch.cuda.Stream] = {}
_COPY_ENGINE_STREAMS_LOCK = threading.Lock()


def _get_copy_engine_stream(device: torch.device) -> torch.cuda.Stream:
    with _COPY_ENGINE_STREAMS_LOCK:
        stream = _COPY_ENGINE_STREAMS.get(device)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            _COPY_ENGINE_STREAMS[device] = stream
        return stream


def _wait_for_work(work) -> None:
    block_current_stream = getattr(work, "block_current_stream", None)
    if block_current_stream is not None:
        block_current_stream()
    else:
        work.wait()


class _AsyncWorkState:
    def __init__(self) -> None:
        self._work = None

    def set(self, work) -> None:
        if self._work is not None:
            raise RuntimeError("an asynchronous collective is already pending")
        self._work = work

    def wait(self) -> None:
        work = self._work
        self._work = None
        if work is None:
            raise RuntimeError("no asynchronous collective is pending")
        _wait_for_work(work)


class _PackedRouteAllGather(torch.autograd.Function):
    """Gather compact expert-id/probability rows with one NCCL operation."""

    @staticmethod
    def forward(
        ctx,
        expert_indices: torch.Tensor,
        scores: torch.Tensor,
        group,
        work_state: _AsyncWorkState,
    ):
        world_size = torch.distributed.get_world_size(group)
        num_tokens, top_k = scores.shape
        index_bytes = top_k * 2
        scores_offset = (index_bytes + 3) & ~3
        row_bytes = scores_offset + top_k * 4
        payload = torch.empty(
            (num_tokens, row_bytes),
            dtype=torch.uint8,
            device=scores.device,
        )
        payload_indices = payload[:, :index_bytes].view(torch.uint16)
        payload_scores = payload[:, scores_offset:].view(torch.float32)
        _pack_route_payload_kernel[(triton.cdiv(num_tokens, 16),)](
            expert_indices,
            scores,
            payload_indices,
            payload_scores,
            indices_stride_m=payload_indices.stride(0),
            scores_stride_m=payload_scores.stride(0),
            num_tokens=num_tokens,
            top_k=top_k,
            block_m=16,
            block_k=triton.next_power_of_2(top_k),
        )
        gathered = torch.empty(
            (world_size * num_tokens, row_bytes),
            dtype=torch.uint8,
            device=scores.device,
        )
        work = torch.distributed.all_gather_into_tensor(
            gathered,
            payload,
            group=group,
            async_op=True,
        )
        work_state.set(work)
        gathered_indices = gathered[:, :index_bytes].view(torch.uint16)
        gathered_scores = gathered[:, scores_offset:].view(torch.float32)
        ctx.group = group
        ctx.num_tokens = num_tokens
        ctx.top_k = top_k
        ctx.mark_non_differentiable(gathered_indices)
        ctx.set_materialize_grads(False)
        return gathered_scores, gathered_indices

    @staticmethod
    def backward(ctx, grad_scores: torch.Tensor, _grad_indices: None):
        local_grad_scores = torch.empty(
            (ctx.num_tokens, ctx.top_k),
            dtype=grad_scores.dtype,
            device=grad_scores.device,
        )
        torch.distributed.reduce_scatter_tensor(
            local_grad_scores,
            grad_scores.contiguous(),
            op=torch.distributed.ReduceOp.SUM,
            group=ctx.group,
        )
        return None, local_grad_scores, None, None


class _CopyEngineAllGatherBuffers(NamedTuple):
    # Local-rank views into the symmetric rank-major inboxes. Quantization
    # writes here directly so dispatch only has to copy to remote peers.
    source_data: torch.Tensor
    source_scale: torch.Tensor
    inbox_data: torch.Tensor
    inbox_scale: torch.Tensor
    inbox_data_handle: object
    inbox_scale_handle: object
    signal: torch.Tensor
    signal_handle: object
    group: object
    rank: int
    world_size: int
    stream: torch.cuda.Stream


@dataclass
class _CopyEngineAllGatherSlot:
    buffers: _CopyEngineAllGatherBuffers
    epoch: int = 0
    leased: bool = False
    release_event: torch.cuda.Event | None = None


class _CopyEngineAllGatherLease:
    def __init__(
        self,
        pool: _CopyEngineAllGatherPool,
        slot: _CopyEngineAllGatherSlot,
    ) -> None:
        self._pool = pool
        self.slot = slot
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._pool.release(self.slot)
        self._released = True

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass


class _CopyEngineAllGatherPool:
    """Share symmetric inboxes across Sonic layers and training steps."""

    def __init__(self) -> None:
        self._slots: dict[
            tuple[torch.device, int, tuple[int, ...], int],
            list[_CopyEngineAllGatherSlot],
        ] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _key(
        x: torch.Tensor,
        group,
    ) -> tuple[torch.device, int, tuple[int, ...], int]:
        return (
            x.device,
            id(group),
            tuple(x.shape),
            torch.distributed.get_world_size(group),
        )

    def acquire(self, x: torch.Tensor, group) -> _CopyEngineAllGatherLease:
        key = self._key(x, group)
        with self._lock:
            slots = self._slots.setdefault(key, [])
            for slot in slots:
                if not slot.leased:
                    slot.leased = True
                    return _CopyEngineAllGatherLease(self, slot)
            slot = _CopyEngineAllGatherSlot(
                buffers=_allocate_copy_engine_all_gather_buffers(x, group),
                leased=True,
            )
            slots.append(slot)
            return _CopyEngineAllGatherLease(self, slot)

    def release(self, slot: _CopyEngineAllGatherSlot) -> None:
        with self._lock:
            if not slot.leased:
                return
            with torch.cuda.device(slot.buffers.source_data.device):
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream())
            slot.release_event = event
            slot.leased = False


def _allocate_copy_engine_all_gather_buffers(
    x: torch.Tensor,
    group,
) -> _CopyEngineAllGatherBuffers:
    world_size = torch.distributed.get_world_size(group)
    rank = torch.distributed.get_rank(group)
    scale_shape = (x.shape[0], x.shape[1] // ACTIVATION_QUANT_SIZE[1])
    inbox_data = symm_mem.empty(
        (world_size * x.shape[0], x.shape[1]),
        dtype=torch.float8_e4m3fn,
        device=x.device,
    )
    inbox_scale = symm_mem.empty(
        (world_size * scale_shape[0], scale_shape[1]),
        dtype=torch.float32,
        device=x.device,
    )
    source_data = inbox_data.narrow(0, rank * x.shape[0], x.shape[0])
    source_scale = inbox_scale.narrow(0, rank * scale_shape[0], scale_shape[0])
    inbox_data_handle = symm_mem.rendezvous(inbox_data, group)
    inbox_scale_handle = symm_mem.rendezvous(inbox_scale, group)
    signal = symm_mem.empty(
        (1,),
        dtype=torch.int64,
        device=x.device,
    )
    signal.zero_()
    return _CopyEngineAllGatherBuffers(
        source_data=source_data,
        source_scale=source_scale,
        inbox_data=inbox_data,
        inbox_scale=inbox_scale,
        inbox_data_handle=inbox_data_handle,
        inbox_scale_handle=inbox_scale_handle,
        signal=signal,
        signal_handle=symm_mem.rendezvous(signal, group),
        group=group,
        rank=rank,
        world_size=world_size,
        stream=_get_copy_engine_stream(x.device),
    )


_COPY_ENGINE_ALL_GATHER_POOL = _CopyEngineAllGatherPool()


class _CopyEngineAllGatherState:
    """Track one in-flight operation backed by the process-wide pool."""

    def __init__(self) -> None:
        self._pending_lease: _CopyEngineAllGatherLease | None = None

    def start(
        self,
        x: torch.Tensor,
        group,
    ) -> FP8BlockwiseTensor:
        if self._pending_lease is not None:
            raise RuntimeError("a Sonic copy-engine all-gather is already pending")
        lease = _COPY_ENGINE_ALL_GATHER_POOL.acquire(x, group)
        slot = lease.slot
        buffers = slot.buffers
        current_stream = torch.cuda.current_stream(x.device)
        if slot.release_event is not None:
            current_stream.wait_event(slot.release_event)
        quant(
            x.contiguous(),
            ACTIVATION_QUANT_SIZE,
            buffers.source_data,
            buffers.source_scale,
        )
        slot.epoch += 1
        self._pending_lease = lease
        overwrite_epoch = 2 * slot.epoch - 1
        ready_epoch = 2 * slot.epoch
        buffers.stream.wait_stream(current_stream)
        with torch.cuda.stream(buffers.stream):
            # Match YCCL's pre-fanout rendezvous: no rank may overwrite a peer's
            # inbox until every peer has finished consuming the previous epoch.
            copy_engine_all_gather.sync_peers(
                buffers.signal,
                buffers.signal_handle.buffer_ptrs,
                buffers.rank,
                overwrite_epoch,
            )
            copy_engine_all_gather.copy_to_symmetric_inboxes(
                buffers.source_data,
                buffers.source_scale,
                buffers.inbox_data_handle.buffer_ptrs,
                buffers.inbox_scale_handle.buffer_ptrs,
                buffers.rank,
                buffers.world_size,
            )
            copy_engine_all_gather.publish_ready(buffers.signal, ready_epoch)
            copy_engine_all_gather.wait_ready(
                buffers.signal,
                buffers.signal_handle.buffer_ptrs,
                ready_epoch,
            )
        result = FP8BlockwiseTensor(
            buffers.inbox_data,
            buffers.inbox_scale,
            quant_block_size=ACTIVATION_QUANT_SIZE,
            grad_dtype=x.dtype,
        )
        result._symmetric_memory_lease = lease
        return result

    def finish(self) -> None:
        lease = self._pending_lease
        if lease is None:
            raise RuntimeError("no Sonic copy-engine all-gather is pending")
        buffers = lease.slot.buffers
        torch.cuda.current_stream(buffers.source_data.device).wait_stream(buffers.stream)
        self._pending_lease = None


class _CopyEngineFP8AllGather(torch.autograd.Function):
    """All-gather FP8 activation shards using CUDA peer-copy engines."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, group, state: _CopyEngineAllGatherState) -> FP8BlockwiseTensor:
        ctx.group = group
        ctx.local_tokens = x.shape[0]
        ctx.hidden = x.shape[1]
        return state.start(x, group)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        local_grad = torch.empty(
            (ctx.local_tokens, ctx.hidden),
            dtype=grad.dtype,
            device=grad.device,
        )
        torch.distributed.reduce_scatter_tensor(
            local_grad,
            grad.contiguous(),
            op=torch.distributed.ReduceOp.SUM,
            group=ctx.group,
        )
        return local_grad, None, None


class _BackwardWeightLayouts:
    def __init__(self) -> None:
        self._backward_weight_layouts: tuple[FP8BlockwiseTensor, FP8BlockwiseTensor] | None = None

    def _prepare_backward_weight_layouts(self, up_gate_proj_weight, down_weight) -> None:
        self._backward_weight_layouts = (
            _transpose_weight(up_gate_proj_weight),
            _transpose_weight(down_weight),
        )

    def _get_down_backward_weight_layout(
        self,
        weight: FP8BlockwiseTensor,
    ) -> FP8BlockwiseTensor:
        layouts = self._backward_weight_layouts
        if layouts is None:
            return _transpose_weight(weight)
        return layouts[1]

    def _take_up_gate_proj_backward_weight_layout(
        self,
        weight: FP8BlockwiseTensor,
    ) -> FP8BlockwiseTensor:
        layouts = self._backward_weight_layouts
        self._backward_weight_layouts = None
        if layouts is None:
            return _transpose_weight(weight)
        return layouts[0]


class _GreenContextState:
    extension: ModuleType | None = None
    device: int | None = None
    requested_sms: int | None = None


_GREEN_CONTEXT_STATE = _GreenContextState()


def _get_green_context(device: torch.device, requested_sms: int):
    device_index = device.index
    assert device_index is not None
    state = _GREEN_CONTEXT_STATE
    if state.extension is None or state.device != device_index or state.requested_sms != requested_sms:
        extension = load_green_context_extension()
        extension.create(device_index, requested_sms)
        state.extension = extension
        state.device = device_index
        state.requested_sms = requested_sms
    return state.extension


class SharedExpertForwardState(NamedTuple):
    output: torch.Tensor
    up: torch.Tensor
    gate: torch.Tensor
    hidden: torch.Tensor
    raw_output: torch.Tensor
    gate_value: torch.Tensor | None


def _shared_expert_forward(
    x: torch.Tensor,
    up_weight: torch.Tensor,
    gate_weight: torch.Tensor,
    down_weight: torch.Tensor,
    shared_gate_weight: torch.Tensor | None,
    green,
) -> SharedExpertForwardState:
    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
    green.green_wait_stream(stream_ptr)
    up = green.mm(x, up_weight, False, True)
    gate = green.mm(x, gate_weight, False, True)
    green.stream_wait_green(stream_ptr)

    hidden = torch.nn.functional.silu(up) * gate
    green.green_wait_stream(stream_ptr)
    raw_output = green.mm(hidden, down_weight, False, True)
    if shared_gate_weight is not None:
        gate_logits = green.mm(x, shared_gate_weight, False, True)
    green.stream_wait_green(stream_ptr)

    if shared_gate_weight is not None:
        gate_value = torch.sigmoid(gate_logits)
        output = raw_output * gate_value
    else:
        gate_value = None
        output = raw_output
    return SharedExpertForwardState(
        output,
        up,
        gate,
        hidden,
        raw_output,
        gate_value,
    )


def _shared_expert_backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    up_weight: torch.Tensor,
    gate_weight: torch.Tensor,
    down_weight: torch.Tensor,
    shared_gate_weight: torch.Tensor | None,
    up: torch.Tensor,
    gate: torch.Tensor,
    hidden: torch.Tensor,
    raw_output: torch.Tensor,
    gate_value: torch.Tensor | None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    shared_gate_weight_grad = None
    if shared_gate_weight is not None:
        assert gate_value is not None
        grad_raw_output = grad_output * gate_value
        grad_gate = (grad_output * raw_output).sum(dim=-1, keepdim=True)
        grad_gate_logits = grad_gate * gate_value * (1.0 - gate_value)
        shared_gate_weight_grad = grad_gate_logits.mT @ x
        x_grad = grad_gate_logits @ shared_gate_weight
    else:
        grad_raw_output = grad_output
        x_grad = torch.zeros_like(x)

    down_weight_grad = grad_raw_output.mT @ hidden
    grad_hidden = grad_raw_output @ down_weight
    silu_up = torch.nn.functional.silu(up)
    sigmoid_up = torch.sigmoid(up)
    grad_up = grad_hidden * gate * sigmoid_up * (1.0 + up * (1.0 - sigmoid_up))
    grad_gate = grad_hidden * silu_up
    up_weight_grad = grad_up.mT @ x
    gate_weight_grad = grad_gate.mT @ x
    x_grad = x_grad + grad_up @ up_weight + grad_gate @ gate_weight
    return (
        x_grad,
        up_weight_grad,
        gate_weight_grad,
        down_weight_grad,
        shared_gate_weight_grad,
    )


class _ExpertReduceScatter(torch.autograd.Function):
    """Reduce-scatter expert output, optionally fusing the shared expert."""

    @staticmethod
    def forward(
        ctx,
        expert_out: torch.Tensor,
        x: torch.Tensor | None,
        up_weight: torch.Tensor | None,
        gate_weight: torch.Tensor | None,
        down_weight: torch.Tensor | None,
        shared_gate_weight: torch.Tensor | None,
        group,
        backward_copy_engine_all_gather: _CopyEngineAllGatherState,
        backward_weights,
        green,
        source_weights,
        record_shared_stats: Callable[[SharedExpertForwardState], None] | None,
    ) -> torch.Tensor:
        world_size = torch.distributed.get_world_size(group)
        out = torch.empty(
            (expert_out.shape[0] // world_size, *expert_out.shape[1:]),
            dtype=expert_out.dtype,
            device=expert_out.device,
        )
        work = torch.distributed.reduce_scatter_tensor(
            out,
            expert_out,
            op=torch.distributed.ReduceOp.SUM,
            group=group,
            async_op=True,
        )

        has_shared = up_weight is not None
        if has_shared:
            assert x is not None
            assert up_weight is not None
            assert gate_weight is not None
            assert down_weight is not None
            assert green is not None
            shared = _shared_expert_forward(
                x,
                up_weight,
                gate_weight,
                down_weight,
                shared_gate_weight,
                green,
            )
            if record_shared_stats is not None:
                record_shared_stats(shared)
            shared_out = shared.output
            up = shared.up
            gate = shared.gate
            hidden = shared.hidden
            shared_raw = shared.raw_output
            shared_gate = shared.gate_value
            tensors_to_save = (
                x,
                up_weight,
                gate_weight,
                down_weight,
                up,
                gate,
                hidden,
                shared_raw,
            )
            if shared_gate_weight is not None:
                assert shared_gate is not None
                tensors_to_save += (shared_gate_weight, shared_gate)
            ctx.save_for_backward(*source_weights, *tensors_to_save)
        else:
            assert gate_weight is None
            assert down_weight is None
            assert shared_gate_weight is None
            assert green is None
            ctx.save_for_backward(*source_weights)

        _wait_for_work(work)
        if has_shared:
            out.add_(shared_out)

        ctx.group = group
        ctx.backward_copy_engine_all_gather = backward_copy_engine_all_gather
        ctx.backward_weights = backward_weights
        ctx.has_shared = has_shared
        ctx.has_shared_gate = shared_gate_weight is not None
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_output = grad_output.contiguous()

        copy_engine_all_gather = ctx.backward_copy_engine_all_gather
        grad_expert_out = copy_engine_all_gather.start(
            grad_output,
            ctx.group,
        )

        up_gate_proj, down_proj, *shared_tensors = ctx.saved_tensors
        if ctx.has_shared:
            if ctx.has_shared_gate:
                (
                    x,
                    up_weight,
                    gate_weight,
                    down_weight,
                    up,
                    gate,
                    hidden,
                    shared_raw,
                    shared_gate_weight,
                    shared_gate,
                ) = shared_tensors
            else:
                (
                    x,
                    up_weight,
                    gate_weight,
                    down_weight,
                    up,
                    gate,
                    hidden,
                    shared_raw,
                ) = shared_tensors
                shared_gate_weight = None
                shared_gate = None
            (
                x_grad,
                up_weight_grad,
                gate_weight_grad,
                down_weight_grad,
                shared_gate_weight_grad,
            ) = _shared_expert_backward(
                grad_output,
                x,
                up_weight,
                gate_weight,
                down_weight,
                shared_gate_weight,
                up,
                gate,
                hidden,
                shared_raw,
                shared_gate,
            )
        else:
            x_grad = None
            up_weight_grad = None
            gate_weight_grad = None
            down_weight_grad = None
            shared_gate_weight_grad = None

        # These transposes are independent of the gathered gradient. Running
        # them here removes them from the expert-backward critical path.
        ctx.backward_weights._prepare_backward_weight_layouts(up_gate_proj, down_proj)
        copy_engine_all_gather.finish()
        return (
            grad_expert_out,
            x_grad,
            up_weight_grad,
            gate_weight_grad,
            down_weight_grad,
            shared_gate_weight_grad,
            None,
            None,
            None,
            None,
            None,
            None,
        )


@torch.compile(fullgraph=True, dynamic=False)
def _adapt_selective_radix_metadata(
    gathered_scores: torch.Tensor,
    selected_indices: torch.Tensor,
    selected_valid: torch.Tensor,
    token_ids: torch.Tensor,
    packed_idx: torch.Tensor,
    max_packed_rows: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    assignments = gathered_scores.numel()
    flat_scores = gathered_scores.flatten()
    selected_scores = torch.where(
        selected_valid,
        flat_scores[selected_indices],
        0.0,
    )

    packed_destinations = torch.where(
        selected_valid,
        packed_idx,
        max_packed_rows,
    )
    packed_scores = selected_scores.new_zeros(max_packed_rows + 1).scatter(
        0,
        packed_destinations,
        selected_scores,
    )[:max_packed_rows]

    combine_destinations = torch.where(
        selected_valid,
        selected_indices,
        assignments,
    )
    combine_scores = (
        selected_scores.new_zeros(assignments + 1)
        .scatter(
            0,
            combine_destinations,
            selected_scores,
        )[:assignments]
        .view_as(gathered_scores)
    )
    combine_inverse_offsets = (
        torch.full(
            (assignments + 1,),
            max_packed_rows,
            dtype=torch.int32,
            device=gathered_scores.device,
        )
        .scatter(
            0,
            combine_destinations,
            torch.where(selected_valid, packed_idx, max_packed_rows).to(torch.int32),
        )[:assignments]
        .view_as(gathered_scores)
    )

    selected_token_ids = torch.where(selected_valid, token_ids, 0)
    return (
        packed_scores,
        selected_token_ids,
        combine_inverse_offsets,
        combine_scores,
    )


def _build_routing_metadata(
    gathered_scores: torch.Tensor,
    gathered_experts: torch.Tensor,
    *,
    local_expert_start: int,
    num_local_experts: int,
    capacity: int,
    collect_drop_stats: bool = False,
) -> tuple[torch.Tensor, SonicRoutingMetadata]:
    """Select local routes and build metadata for the Sonic expert kernels."""
    num_tokens, _top_k = gathered_experts.shape
    max_packed_rows = math.ceil((capacity + num_local_experts * 128) / 128) * 128
    (
        selected_indices,
        selected_valid,
        _selected_experts,
        _local_positions,
        token_ids,
        _topk_slots,
        _counts,
        _aligned_counts,
        expert_offsets,
        packed_idx,
        packed_assignment,
    ) = selective_radix(
        gathered_scores,
        gathered_experts,
        local_expert_start,
        num_local_experts,
        capacity,
        max_packed_rows,
    )
    (
        packed_scores,
        selected_token_ids,
        combine_inverse_offsets,
        combine_scores,
    ) = _adapt_selective_radix_metadata(
        gathered_scores,
        selected_indices,
        selected_valid,
        token_ids,
        packed_idx,
        max_packed_rows,
    )

    total_padded_m = dqaccum_total_padded_m(
        max_packed_rows,
        num_local_experts,
    )
    x_gather_idx = torch.empty(
        max_packed_rows,
        dtype=torch.int32,
        device=gathered_scores.device,
    )
    padded_gather_idx = torch.empty(
        total_padded_m,
        dtype=torch.int32,
        device=gathered_scores.device,
    )
    padded_grouped_idx = torch.empty_like(padded_gather_idx)
    build_sonic_gather_metadata_kernel[(triton.cdiv(max_packed_rows, 128),)](
        expert_offsets,
        selected_token_ids,
        packed_assignment,
        x_gather_idx,
        padded_gather_idx,
        0,
        capacity,
        max_packed_rows,
        experts=num_local_experts,
        BLOCK=128,
    )
    build_padded_identity_kernel[(triton.cdiv(max_packed_rows, 128),)](
        expert_offsets,
        padded_grouped_idx,
        max_packed_rows,
        experts=num_local_experts,
        BLOCK=128,
    )
    num_dropped_tokens = None
    if collect_drop_stats:
        expert_ids = gathered_experts.int()
        local_routes = (expert_ids >= local_expert_start) & (expert_ids < local_expert_start + num_local_experts)
        num_dropped_tokens = (local_routes.sum() - selected_valid.sum()).float()
    return packed_scores, SonicRoutingMetadata(
        x_gather_idx=x_gather_idx,
        cu_seqlens=expert_offsets,
        padded_gather_idx=padded_gather_idx,
        padded_grouped_idx=padded_grouped_idx,
        total_padded_m=total_padded_m,
        num_tokens=num_tokens,
        combine_inverse_offsets=combine_inverse_offsets,
        combine_scores=combine_scores,
        backward_weight_layouts=_BackwardWeightLayouts(),
        num_dropped_tokens=num_dropped_tokens,
    )


def _masked_router_stats(
    routed_logits: torch.Tensor,
    top_k_indices: torch.Tensor,
    padding_mask: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    valid_routes = (~padding_mask).unsqueeze(1).expand_as(top_k_indices)
    counts = torch.zeros(
        num_experts,
        dtype=torch.int32,
        device=top_k_indices.device,
    )
    counts.scatter_add_(
        0,
        top_k_indices.flatten(),
        valid_routes.flatten().to(torch.int32),
    )
    prob_sum = torch.softmax(routed_logits.float(), dim=-1).masked_fill(padding_mask.unsqueeze(1), 0.0).sum(dim=0)
    return prob_sum, counts


def _activation_scale_for_quack(x: FP8BlockwiseTensor) -> torch.Tensor:
    """Return logically [M, K-block] scales in QuACK's M-contiguous layout."""
    assert x._quant_block_size == ACTIVATION_QUANT_SIZE
    return x._scale


def _gather_activation_sfa(
    x: FP8BlockwiseTensor,
    padded_gather_idx: torch.Tensor,
    total_padded: int,
) -> torch.Tensor:
    scale = _activation_scale_for_quack(x)
    if scale.stride(-2) == 1:
        return gather_padded_sfa(scale, padded_gather_idx, total_padded)
    if not scale.is_contiguous():
        raise ValueError("activation scales must be M-contiguous or row-major")
    scale_cols = scale.shape[1]
    gathered = torch.empty(
        (scale_cols, total_padded),
        dtype=torch.float32,
        device=scale.device,
    ).mT
    _gather_padded_sfa_rowmajor_kernel[(triton.cdiv(total_padded, 128),)](
        scale,
        padded_gather_idx,
        gathered,
        scale.shape[0],
        total_padded,
        scale_cols=scale_cols,
        block_cols=triton.next_power_of_2(scale_cols),
        block_m=128,
    )
    return gathered


def _transpose_weight(weight: FP8BlockwiseTensor) -> FP8BlockwiseTensor:
    data, scale = transpose_weight_qsc(weight._data, weight._scale)
    return FP8BlockwiseTensor(
        data,
        scale,
        quant_block_size=WEIGHT_QUANT_SIZE,
        grad_dtype=weight._grad_dtype,
    )


def _mxfp8_grouped_gemm(
    a: FP8BlockwiseTensor,
    b: FP8BlockwiseTensor,
    cu_seqlens: torch.Tensor,
    padded_grouped_idx: torch.Tensor,
    total_padded_m: int,
) -> torch.Tensor:
    assert a._quant_block_size == ACTIVATION_QUANT_SIZE
    assert b._quant_block_size == WEIGHT_QUANT_SIZE
    _, result = mxfp8_gemm_act_sm90(
        a._data,
        b._data.mT,
        _gather_activation_sfa(a, padded_grouped_idx, total_padded_m),
        b._scale.mT,
        out_dtype=torch.bfloat16,
        postact_dtype=torch.bfloat16,
        cu_seqlens_m=cu_seqlens,
        store_preact=False,
    )
    return result


class _ToMContiguousFP8(torch.autograd.Function):
    """Quantize an activation using the scale layout required by QuACK."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> FP8BlockwiseTensor:
        data, scale = quantize_act(x)
        return FP8BlockwiseTensor(
            data,
            scale,
            quant_block_size=ACTIVATION_QUANT_SIZE,
            grad_dtype=x.dtype,
        )

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        return grad


class _UpProjectionFP8(torch.autograd.Function):
    """Sonic-MoE-style MXFP8 gated up projection."""

    @staticmethod
    def forward(
        ctx,
        x: FP8BlockwiseTensor,
        weight: FP8BlockwiseTensor,
        cu_seqlens: torch.Tensor,
        x_gather_idx: torch.Tensor,
        inverse_offsets: torch.Tensor,
        padded_gather_idx: torch.Tensor,
        padded_grouped_idx: torch.Tensor,
        total_padded_m: int,
        top_k: int,
        num_tokens: int,
        backward_weights,
    ) -> tuple[FP8BlockwiseTensor, torch.Tensor]:
        _, twice_intermediate_size, _ = weight.shape
        num_routes = x_gather_idx.numel()
        preact = torch.empty(
            num_routes,
            twice_intermediate_size,
            dtype=torch.bfloat16,
            device=x.device,
        )
        postact = torch.empty(
            num_routes,
            twice_intermediate_size // 2,
            dtype=torch.bfloat16,
            device=x.device,
        )
        mxfp8_gemm_gated_tuned_sm90.fn(
            x._data,
            weight._data.mT,
            _gather_activation_sfa(x, padded_gather_idx, total_padded_m),
            weight._scale.mT,
            preact,
            postact,
            None,
            None,
            "swiglu",
            cu_seqlens,
            x_gather_idx,
            False,
            config=_EXPERT_GEMM_CONFIG,
        )
        postact_data, postact_scale = quantize_act(postact)
        postact_fp8 = FP8BlockwiseTensor(
            postact_data,
            postact_scale,
            quant_block_size=ACTIVATION_QUANT_SIZE,
            grad_dtype=None,
        )
        ctx.save_for_backward(
            x,
            weight,
            cu_seqlens,
            x_gather_idx,
            inverse_offsets,
            padded_grouped_idx,
        )
        ctx.total_padded_m = total_padded_m
        ctx.top_k = top_k
        ctx.num_tokens = num_tokens
        ctx.backward_weights = backward_weights
        ctx.mark_non_differentiable(postact_fp8)
        ctx.set_materialize_grads(False)
        return postact_fp8, preact

    @staticmethod
    def backward(
        ctx,
        _: None,
        grad_preact: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    ]:
        (
            x,
            weight,
            cu_seqlens,
            x_gather_idx,
            inverse_offsets,
            padded_grouped_idx,
        ) = ctx.saved_tensors
        grad_preact_fp8 = _ToMContiguousFP8.apply(grad_preact)
        weight_t = ctx.backward_weights._take_up_gate_proj_backward_weight_layout(
            weight,
        )
        x_grad_grouped = _mxfp8_grouped_gemm(
            grad_preact_fp8,
            weight_t,
            cu_seqlens,
            padded_grouped_idx,
            ctx.total_padded_m,
        )
        x_grad = torch.empty(
            ctx.num_tokens,
            x_grad_grouped.shape[1],
            dtype=x_grad_grouped.dtype,
            device=x_grad_grouped.device,
        )
        token_gather_and_sum_varlen_K_triton(
            x_grad_grouped,
            None,
            x_grad,
            inverse_offsets.flatten(),
            inverse_offsets,
            x_grad.shape[0],
            ctx.top_k,
            x_grad_grouped.shape[1],
            False,
            fixed_inverse_offsets=True,
        )
        x_bf16 = dequant(
            x._data,
            x._scale,
            quant_block_size=ACTIVATION_QUANT_SIZE,
        )
        weight_grad = torch.empty(
            weight.shape,
            dtype=x_bf16.dtype,
            device=x_bf16.device,
        )
        gemm(
            x_bf16.T,
            grad_preact,
            out=weight_grad.mT,
            cu_seqlens_k=cu_seqlens,
            A_idx=x_gather_idx,
            dynamic_scheduler=False,
        )
        return (
            x_grad,
            weight_grad,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _DownProjectionFP8(torch.autograd.Function):
    """Sonic-MoE-style MXFP8 down projection with fused dGated backward."""

    @staticmethod
    def forward(
        ctx,
        postact: FP8BlockwiseTensor,
        preact: torch.Tensor,
        weight: FP8BlockwiseTensor,
        top_k_scores: torch.Tensor,
        metadata: SonicRoutingMetadata,
        backward_weights,
    ) -> torch.Tensor:
        x_gather_idx = metadata.x_gather_idx
        cu_seqlens = metadata.cu_seqlens
        num_tokens = metadata.num_tokens
        out = _mxfp8_grouped_gemm(
            postact,
            weight,
            cu_seqlens,
            metadata.padded_grouped_idx,
            metadata.total_padded_m,
        )
        combined = torch.empty(
            num_tokens,
            out.shape[1],
            dtype=out.dtype,
            device=out.device,
        )
        _router_forward(
            out,
            combined,
            metadata.combine_scores.flatten(),
            metadata.combine_inverse_offsets.flatten(),
            metadata.combine_inverse_offsets.flatten(),
            metadata.combine_inverse_offsets.shape[1],
            out.shape[1],
            False,
            True,
        )
        ctx.save_for_backward(
            preact,
            weight,
            top_k_scores,
            cu_seqlens,
            x_gather_idx,
            metadata.padded_gather_idx,
        )
        ctx.total_padded_m = metadata.total_padded_m
        ctx.backward_weights = backward_weights
        return combined

    @staticmethod
    def backward(
        ctx,
        grad_out: torch.Tensor | FP8BlockwiseTensor,
    ) -> tuple[None, torch.Tensor, torch.Tensor, torch.Tensor, None, None]:
        (
            preact,
            weight,
            top_k_scores,
            cu_seqlens,
            x_gather_idx,
            padded_gather_idx,
        ) = ctx.saved_tensors
        if isinstance(grad_out, FP8BlockwiseTensor):
            grad_out_fp8 = grad_out
            grad_out_bf16 = dequant(
                grad_out._data,
                grad_out._scale,
                quant_block_size=ACTIVATION_QUANT_SIZE,
            )
        else:
            grad_out_bf16 = grad_out.contiguous()
            grad_out_fp8 = _ToMContiguousFP8.apply(grad_out_bf16)
        weight_t = ctx.backward_weights._get_down_backward_weight_layout(weight)
        # The QuACK dGated epilogue requires a 32-bit-aligned scale vector.
        # Router scores are float32 in normal YDT execution, but keep the expert
        # implementation robust to lower-precision callers and focused tests.
        grouped_scores = top_k_scores.flatten().to(torch.float32)
        grad_preact, postact, score_grad_grouped = mxfp8_gemm_dgated_sm90(
            grad_out_fp8._data,
            weight_t._data.mT,
            _gather_activation_sfa(
                grad_out_fp8,
                padded_gather_idx,
                ctx.total_padded_m,
            ),
            weight_t._scale.mT,
            preact,
            colvec_scale=grouped_scores,
            activation="swiglu",
            colvec_reduce=True,
            cu_seqlens_m=cu_seqlens,
            A_idx=x_gather_idx,
            config=_EXPERT_GEMM_CONFIG,
        )
        weight_grad = torch.empty(
            weight.shape,
            dtype=grad_out_bf16.dtype,
            device=grad_out_bf16.device,
        )
        gemm(
            grad_out_bf16.T,
            postact,
            out=weight_grad,
            cu_seqlens_k=cu_seqlens,
            A_idx=x_gather_idx,
            dynamic_scheduler=False,
        )
        return (
            None,
            grad_preact,
            weight_grad,
            score_grad_grouped.to(top_k_scores.dtype).view_as(top_k_scores),
            None,
            None,
        )


def expert_forward(
    x: FP8BlockwiseTensor,
    top_k_expert_scores: torch.Tensor,
    metadata: SonicRoutingMetadata,
    up_gate_proj: FP8BlockwiseTensor,
    down_proj: FP8BlockwiseTensor,
) -> torch.Tensor:
    if not isinstance(metadata, SonicRoutingMetadata):
        raise TypeError("Sonic FP8 requires SonicRoutingMetadata")
    x_gather_idx = metadata.x_gather_idx
    cu_seqlens = metadata.cu_seqlens
    backward_weights = metadata.backward_weight_layouts
    postact, preact = _UpProjectionFP8.apply(
        x,
        up_gate_proj,
        cu_seqlens,
        x_gather_idx,
        metadata.combine_inverse_offsets,
        metadata.padded_gather_idx,
        metadata.padded_grouped_idx,
        metadata.total_padded_m,
        metadata.combine_inverse_offsets.shape[1],
        metadata.num_tokens,
        backward_weights,
    )
    return _DownProjectionFP8.apply(
        postact,
        preact,
        down_proj,
        top_k_expert_scores,
        metadata,
        backward_weights,
    )


class ExpertParallelRuntime:
    def __init__(self) -> None:
        self._route_all_gather = _AsyncWorkState()
        self._copy_engine_all_gather = _CopyEngineAllGatherState()
        self._backward_copy_engine_all_gather = _CopyEngineAllGatherState()

    def begin_dispatch(self, x: torch.Tensor, group) -> FP8BlockwiseTensor:
        return _CopyEngineFP8AllGather.apply(x, group, self._copy_engine_all_gather)

    def route(
        self,
        router_logits: torch.Tensor,
        top_k: int,
        group,
        local_expert_start: int,
        num_local_experts: int,
        capacity_factor: float | None,
        padding_mask: torch.Tensor | None = None,
        collect_drop_stats: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, SonicRoutingMetadata]:
        top_k_indices, top_k_scores, _, prob_sum, counts = topk_softmax_lbl_stats(router_logits, top_k)
        if padding_mask is not None:
            prob_sum, counts = _masked_router_stats(
                router_logits,
                top_k_indices,
                padding_mask,
                router_logits.shape[-1],
            )
        counts = counts.to(torch.int32)
        gathered_scores, gathered_indices = _PackedRouteAllGather.apply(
            top_k_indices,
            top_k_scores,
            group,
            self._route_all_gather,
        )
        self._route_all_gather.wait()
        capacity = gathered_scores.numel()
        if capacity_factor is not None:
            capacity = min(
                math.ceil(gathered_scores.shape[0] * top_k * capacity_factor / torch.distributed.get_world_size(group)),
                capacity,
            )
        retained_scores, metadata = _build_routing_metadata(
            gathered_scores,
            gathered_indices,
            local_expert_start=local_expert_start,
            num_local_experts=num_local_experts,
            capacity=capacity,
            collect_drop_stats=collect_drop_stats,
        )
        self._copy_engine_all_gather.finish()
        return retained_scores, prob_sum, counts, metadata

    def combine(
        self,
        out: torch.Tensor,
        metadata: SonicRoutingMetadata,
        group,
        source_weights: tuple[FP8BlockwiseTensor, FP8BlockwiseTensor],
        *,
        x: torch.Tensor | None = None,
        up_weight: torch.Tensor | None = None,
        gate_weight: torch.Tensor | None = None,
        down_weight: torch.Tensor | None = None,
        shared_gate_weight: torch.Tensor | None = None,
        record_shared_stats: Callable[[SharedExpertForwardState], None] | None = None,
    ) -> torch.Tensor:
        green = None
        if up_weight is not None:
            assert x is not None
            green = _get_green_context(x.device, 96)
        return _ExpertReduceScatter.apply(
            out,
            x,
            up_weight,
            gate_weight,
            down_weight,
            shared_gate_weight,
            group,
            self._backward_copy_engine_all_gather,
            metadata.backward_weight_layouts,
            green,
            source_weights,
            record_shared_stats,
        )
