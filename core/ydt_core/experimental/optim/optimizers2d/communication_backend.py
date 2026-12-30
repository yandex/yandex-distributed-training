import abc
import logging
from collections.abc import Callable, Sequence
from typing import Any, ClassVar

import attrs
import cattrs
import torch
import torch.distributed as dist
import torch.nn as nn
from cattrs.strategies import configure_tagged_union
from torch import Tensor

try:
    import yccl

    _HAS_YCCL = True
except ImportError:
    yccl = None
    _HAS_YCCL = False

_log = logging.getLogger(__name__)


class DistributedAllToAllCommunicationBackend(abc.ABC):
    """Abstract all-to-all communication backend."""

    process_group: dist.ProcessGroup | None = None

    @abc.abstractmethod
    def validate_backend(self) -> None:
        """Validate distributed backend compatibility."""

    @abc.abstractmethod
    def gather_shard_numels(
        self,
        local_numel: Tensor,
        world_size: int,
    ) -> list[int]:
        """All-gather local numels from every rank and return as a flat list."""

    @abc.abstractmethod
    def all_reduce_max(self, tensor: Tensor) -> None:
        """In-place all-reduce *tensor* with the MAX operation."""

    def initialize_buffers(
        self,
        *,
        max_numel: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        """Optional pre-allocation hook for communication buffers."""
        return None

    @property
    def has_pinned_a2a_buffers(self) -> bool:
        """Whether the backend keeps a single shared send/recv buffer pair.

        ``True`` means :py:meth:`chunked_all_to_all` writes into and
        returns views of a pinned buffer reused across calls — at most
        one exchange can use this context at a time. Concurrent pipelines need
        independent contexts and must consume each receive view on its own
        stream before that context's next exchange.
        """
        return False

    def close(self) -> None:
        """Release resources after the executor has joined all CUDA work."""
        return None

    def make_overlap_transports(
        self,
    ) -> tuple[
        "DistributedAllToAllCommunicationBackend",
        "DistributedAllToAllCommunicationBackend",
    ]:
        """Select gather and scatter transports for the pipeline."""
        raise NotImplementedError(
            "This transport does not support concurrent exchanges"
        )

    def flush_profiling_events(self) -> None:
        """Flush any backend-side profiling events onto the current stream.

        Backends that support native profiling (e.g. YCCL via
        ``Handle.process_profiling_events_on_stream``) override this to
        emit their internal comm-side ranges into the active CUDA
        profiler trace. Default is a no-op.

        Callers should invoke this once at the end of each optimizer
        step on a stream that has captured all comm work of that step,
        so the emitted events line up with the comm kernels in the
        trace.
        """
        return None

    def chunked_all_to_all(
        self,
        *,
        input_split_sizes: list[int],
        output_split_sizes: list[int],
        dtype: torch.dtype,
        device: torch.device,
        pack: Callable[[Tensor], None],
        dst_offsets: list[int] | None = None,
    ) -> Tensor:
        """Run a chunked all-to-all with caller-supplied send-buffer packing.

        ``pack(send_view)`` is invoked with a 1-D buffer of length
        ``sum(input_split_sizes)`` and the requested ``dtype`` on
        ``device`` and must write the full send payload. The function
        then returns the recv buffer (1-D, length
        ``sum(output_split_sizes)``).

        The exact lifetime semantics depend on
        :py:attr:`has_pinned_a2a_buffers`:

        * ``False`` (default / NCCL): each call dynamically allocates
          fresh send and recv buffers. The returned recv tensor is
          independent — keep a reference until you're done with it.
        * ``True`` (YCCL): the send view aliases the backend's pinned
          send buffer; the returned recv view aliases the pinned recv
          buffer. **Both views are invalidated by the next call to any
          all-to-all on this backend.** Consume the recv data before
          issuing the next call.

        ``dst_offsets`` is an optional optimization for backends that
        need per-rank destination offsets (currently YCCL). When the
        layout is statically known, callers can compute them once and
        pass them in to avoid a per-call cross-rank ``all_gather``.
        Backends that do not need ``dst_offsets`` (NCCL) ignore the
        argument.
        """
        raise NotImplementedError(
            "chunked_all_to_all must be implemented by concrete backends."
        )

    def all_gather_replicated_unit(
        self,
        *,
        local_shard: Tensor,
        shard_sizes: list[int],
        rank: int,
        world_size: int,
    ) -> Tensor:
        """Gather one BF16 unit to all ranks; consume it before the next exchange."""
        raise NotImplementedError("This transport does not support replicated Muon")

    def gather_units(
        self,
        *,
        local_shards: list[Tensor],
        shard_sizes: list[list[int]],
        owner_ranks: list[int],
        unit_shapes: list[tuple[int, ...]],
        rank: int,
        world_size: int,
        dst_offsets: list[int] | None = None,
        use_batched_buffer_copies: bool = True,
    ) -> tuple[Tensor, list[list[Tensor] | None]]:
        """Gather explicit-owner units; received parts alias the returned buffer.

        Materialize owned inputs before the next exchange: a pinned transport
        reuses its receive storage. Unit order within every peer region is stable.
        """
        num_units = len(local_shards)
        if not num_units:
            return torch.zeros(0, dtype=_COMM_DTYPE, device=_pick_device([])), []
        owned = _collect_owned_positions(owner_ranks, rank)
        _validate_unit_numels(owned, unit_shapes, shard_sizes)
        input_sizes = _gather_input_split_sizes(
            owner_ranks, shard_sizes, rank, world_size
        )
        output_sizes = _gather_output_split_sizes(owned, shard_sizes, world_size)

        def pack(send: Tensor) -> None:
            self.pack_gather_into(
                send_view=send,
                local_shards=local_shards,
                owner_ranks=owner_ranks,
                shard_sizes=shard_sizes,
                input_split_sizes=input_sizes,
                rank=rank,
                num_units=num_units,
                use_batched_buffer_copies=use_batched_buffer_copies,
            )

        received = self.chunked_all_to_all(
            input_split_sizes=input_sizes,
            output_split_sizes=output_sizes,
            dtype=_COMM_DTYPE,
            device=_pick_device(local_shards),
            pack=pack,
            dst_offsets=dst_offsets,
        )
        return received, self._build_unit_parts(
            recv_buffer=received,
            my_owned_positions=owned,
            shard_sizes=shard_sizes,
            output_split_sizes=output_sizes,
            num_units=num_units,
            world_size=world_size,
        )

    def scatter_units(
        self,
        *,
        unit_updates: list[Tensor | None],
        shard_sizes: list[list[int]],
        owner_ranks: list[int],
        rank: int,
        world_size: int,
        dst_offsets: list[int] | None = None,
        use_batched_buffer_copies: bool = True,
    ) -> tuple[Tensor, list[Tensor]]:
        """Return local update views, valid until the next pinned exchange."""
        num_units = len(unit_updates)
        if not num_units:
            return torch.zeros(0, dtype=_COMM_DTYPE, device=_pick_device([])), []
        owned = _collect_owned_positions(owner_ranks, rank)
        input_sizes = _scatter_input_split_sizes(owned, shard_sizes, world_size)
        output_sizes = _scatter_output_split_sizes(
            owner_ranks, shard_sizes, rank, world_size, num_units
        )

        def pack(send: Tensor) -> None:
            self.pack_scatter_into(
                send_view=send,
                unit_updates=unit_updates,
                my_owned_positions=owned,
                shard_sizes=shard_sizes,
                input_split_sizes=input_sizes,
                world_size=world_size,
                use_batched_buffer_copies=use_batched_buffer_copies,
            )

        received = self.chunked_all_to_all(
            input_split_sizes=input_sizes,
            output_split_sizes=output_sizes,
            dtype=_COMM_DTYPE,
            device=_pick_device(unit_updates),
            pack=pack,
            dst_offsets=dst_offsets,
        )
        return received, self._build_unit_scatter_views(
            recv_buffer=received,
            owner_ranks=owner_ranks,
            shard_sizes=shard_sizes,
            output_split_sizes=output_sizes,
            num_units=num_units,
            rank=rank,
            world_size=world_size,
        )

    def pack_gather_into(
        self,
        *,
        send_view: Tensor,
        local_shards: list[Tensor],
        owner_ranks: list[int],
        shard_sizes: list[list[int]],
        input_split_sizes: list[int],
        rank: int,
        num_units: int,
        use_batched_buffer_copies: bool = True,
    ) -> None:
        if use_batched_buffer_copies:
            dsts, srcs = self._build_gather_pack_pairs(
                send_view=send_view,
                local_shards=local_shards,
                owner_ranks=owner_ranks,
                shard_sizes=shard_sizes,
                input_split_sizes=input_split_sizes,
                rank=rank,
                num_units=num_units,
            )
            if dsts:
                torch._foreach_copy_(dsts, srcs)
            return

        write_pos = _cumulative_starts(input_split_sizes)
        for i in range(num_units):
            size = shard_sizes[i][rank]
            if size == 0:
                continue
            dst = owner_ranks[i]
            dst_pos = write_pos[dst]
            send_view[dst_pos : dst_pos + size].copy_(local_shards[i])
            write_pos[dst] = dst_pos + size

    def _build_gather_pack_pairs(
        self,
        *,
        send_view: Tensor,
        local_shards: list[Tensor],
        owner_ranks: list[int],
        shard_sizes: list[list[int]],
        input_split_sizes: list[int],
        rank: int,
        num_units: int,
    ) -> tuple[list[Tensor], list[Tensor]]:
        write_pos = _cumulative_starts(input_split_sizes)
        dsts: list[Tensor] = []
        srcs: list[Tensor] = []
        for i in range(num_units):
            size = shard_sizes[i][rank]
            if size == 0:
                continue
            dst = owner_ranks[i]
            dst_pos = write_pos[dst]
            dsts.append(send_view.narrow(0, dst_pos, size))
            srcs.append(local_shards[i])
            write_pos[dst] = dst_pos + size
        return dsts, srcs

    def _build_unit_parts(
        self,
        *,
        recv_buffer: Tensor,
        my_owned_positions: list[int],
        shard_sizes: list[list[int]],
        output_split_sizes: list[int],
        num_units: int,
        world_size: int,
    ) -> list[list[Tensor] | None]:
        src_section_start = _cumulative_starts(output_split_sizes)

        # Per-src cumulative offset of each owned chunk inside its src
        # region: position ``pos`` and source ``src`` start at the running
        # sum of ``shard_sizes[j][src]`` for chunks ``j`` we own that
        # precede ``pos``.
        n_owned = len(my_owned_positions)
        offset_in_src = [[0] * world_size for _ in range(n_owned)]
        running_per_src = [0] * world_size
        for pos, unit_idx in enumerate(my_owned_positions):
            for src in range(world_size):
                offset_in_src[pos][src] = running_per_src[src]
                running_per_src[src] += shard_sizes[unit_idx][src]

        per_unit_parts: list[list[Tensor] | None] = [None] * num_units
        for pos, unit_idx in enumerate(my_owned_positions):
            parts: list[Tensor] = []
            for src in range(world_size):
                size = shard_sizes[unit_idx][src]
                if size == 0:
                    continue
                start = src_section_start[src] + offset_in_src[pos][src]
                parts.append(recv_buffer[start : start + size])
            per_unit_parts[unit_idx] = parts
        return per_unit_parts

    def pack_scatter_into(
        self,
        *,
        send_view: Tensor,
        unit_updates: list[Tensor | None],
        my_owned_positions: list[int],
        shard_sizes: list[list[int]],
        input_split_sizes: list[int],
        world_size: int,
        use_batched_buffer_copies: bool = True,
    ) -> None:
        if use_batched_buffer_copies:
            dsts, srcs = self._build_scatter_pack_pairs(
                send_view=send_view,
                unit_updates=unit_updates,
                my_owned_positions=my_owned_positions,
                shard_sizes=shard_sizes,
                input_split_sizes=input_split_sizes,
                world_size=world_size,
            )
            if dsts:
                torch._foreach_copy_(dsts, srcs)
            return

        write_pos = _cumulative_starts(input_split_sizes)
        for unit_idx in my_owned_positions:
            update_flat = unit_updates[unit_idx]
            assert update_flat is not None
            update_flat = update_flat.reshape(-1)
            chunk_off = 0
            for dst in range(world_size):
                size = shard_sizes[unit_idx][dst]
                if size > 0:
                    dst_pos = write_pos[dst]
                    send_view[dst_pos : dst_pos + size].copy_(
                        update_flat[chunk_off : chunk_off + size]
                    )
                    write_pos[dst] = dst_pos + size
                chunk_off += size

    def _build_scatter_pack_pairs(
        self,
        *,
        send_view: Tensor,
        unit_updates: list[Tensor | None],
        my_owned_positions: list[int],
        shard_sizes: list[list[int]],
        input_split_sizes: list[int],
        world_size: int,
    ) -> tuple[list[Tensor], list[Tensor]]:
        write_pos = _cumulative_starts(input_split_sizes)
        dsts: list[Tensor] = []
        srcs: list[Tensor] = []
        for unit_idx in my_owned_positions:
            update_flat = unit_updates[unit_idx]
            assert update_flat is not None
            update_flat = update_flat.reshape(-1)
            chunk_off = 0
            for dst in range(world_size):
                size = shard_sizes[unit_idx][dst]
                if size > 0:
                    dst_pos = write_pos[dst]
                    dsts.append(send_view.narrow(0, dst_pos, size))
                    srcs.append(update_flat.narrow(0, chunk_off, size))
                    write_pos[dst] = dst_pos + size
                chunk_off += size
        return dsts, srcs

    def _build_unit_scatter_views(
        self,
        *,
        recv_buffer: Tensor,
        owner_ranks: list[int],
        shard_sizes: list[list[int]],
        output_split_sizes: list[int],
        num_units: int,
        rank: int,
        world_size: int,
    ) -> list[Tensor]:
        src_section_start = _cumulative_starts(output_split_sizes)

        # Per-chunk offset inside its owner's src region: running sum of
        # ``shard_sizes[j][rank]`` over chunks ``j`` owned by the
        # same source that precede ``i`` in chunk-index order.
        offset_in_src = [0] * num_units
        running_per_owner = [0] * world_size
        for i in range(num_units):
            owner = owner_ranks[i]
            offset_in_src[i] = running_per_owner[owner]
            running_per_owner[owner] += shard_sizes[i][rank]

        result: list[Tensor] = []
        for i in range(num_units):
            size = shard_sizes[i][rank]
            if size == 0:
                result.append(recv_buffer[:0])
                continue
            owner = owner_ranks[i]
            start = src_section_start[owner] + offset_in_src[i]
            result.append(recv_buffer[start : start + size])
        return result


_COMM_DTYPE = torch.bfloat16


def _cumulative_starts(sizes: list[int]) -> list[int]:
    """Return per-index cumulative start offsets (a.k.a. exclusive prefix sum).

    ``_cumulative_starts([3, 1, 4]) == [0, 3, 4]``. Used to translate the
    per-rank split sizes of an ``all_to_all_single`` into the absolute
    byte offsets inside the contiguous send/receive buffer.
    """
    starts = [0] * len(sizes)
    cumul = 0
    for i, s in enumerate(sizes):
        starts[i] = cumul
        cumul += s
    return starts


def _validate_replicated_shard(
    local_shard: Tensor, shard_sizes: list[int], rank: int, world_size: int
) -> None:
    if (
        not 0 <= rank < world_size
        or len(shard_sizes) != world_size
        or any(size < 0 for size in shard_sizes)
        or not any(shard_sizes)
        or local_shard.numel() != shard_sizes[rank]
    ):
        raise ValueError("Invalid replicated Muon shard layout")


def _shape_numel(shape: tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def _pick_device(candidates: Sequence[Tensor | None]) -> torch.device:
    """Pick a CUDA device from the first non-empty tensor; fall back to CPU."""
    for t in candidates:
        if t is not None and t.device is not None:
            return t.device
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _collect_owned_positions(owner_ranks: list[int], rank: int) -> list[int]:
    """Indices of chunks this rank owns, in chunk-index order."""
    return [i for i in range(len(owner_ranks)) if owner_ranks[i] == rank]


def _gather_input_split_sizes(
    owner_ranks: list[int],
    shard_sizes: list[list[int]],
    rank: int,
    world_size: int,
) -> list[int]:
    """Per-destination total of what *this* rank sends during gather.

    ``input_split_sizes[dst]`` = sum over chunks ``i`` owned by ``dst`` of
    this rank's contribution to chunk ``i``.
    """
    sizes = [0] * world_size
    for i in range(len(owner_ranks)):
        sizes[owner_ranks[i]] += shard_sizes[i][rank]
    return sizes


def _gather_output_split_sizes(
    my_owned_positions: list[int],
    shard_sizes: list[list[int]],
    world_size: int,
) -> list[int]:
    """Per-source total of what *this* rank receives during gather.

    ``output_split_sizes[src]`` = sum over chunks this rank owns of the
    contribution coming from ``src``.
    """
    sizes = [0] * world_size
    for unit_idx in my_owned_positions:
        for src in range(world_size):
            sizes[src] += shard_sizes[unit_idx][src]
    return sizes


def _scatter_input_split_sizes(
    my_owned_positions: list[int],
    shard_sizes: list[list[int]],
    world_size: int,
) -> list[int]:
    """Per-destination total of what *this* rank sends during scatter."""
    sizes = [0] * world_size
    for unit_idx in my_owned_positions:
        for dst in range(world_size):
            sizes[dst] += shard_sizes[unit_idx][dst]
    return sizes


def _scatter_output_split_sizes(
    owner_ranks: list[int],
    shard_sizes: list[list[int]],
    rank: int,
    world_size: int,
    num_units: int,
) -> list[int]:
    """Per-source total of what *this* rank receives during scatter."""
    sizes = [0] * world_size
    for i in range(num_units):
        sizes[owner_ranks[i]] += shard_sizes[i][rank]
    return sizes


def _validate_unit_numels(
    my_owned_positions: list[int],
    unit_shapes: list[tuple[int, ...]],
    shard_sizes: list[list[int]],
) -> None:
    """Sanity check that ``prod(shape) == sum(shard sizes)`` for every owned chunk."""
    for unit_idx in my_owned_positions:
        expected = _shape_numel(unit_shapes[unit_idx])
        actual = sum(shard_sizes[unit_idx])
        if expected != actual:
            raise RuntimeError(
                f"Computation unit #{unit_idx} shape "
                f"{unit_shapes[unit_idx]} (numel {expected}) does not "
                f"match sum of shard sizes ({actual})."
            )


class NcclAllToAllCommunicationBackend(DistributedAllToAllCommunicationBackend):
    """NCCL all-to-all communication backend."""

    def __init__(self, process_group: dist.ProcessGroup | None = None) -> None:
        self.process_group = process_group

    def make_overlap_transports(
        self,
    ) -> tuple["NcclAllToAllCommunicationBackend", "NcclAllToAllCommunicationBackend"]:
        # NCCL allocates per-exchange buffers; both streams borrow the FSDP group.
        return self, self

    def validate_backend(self) -> None:
        if not dist.is_initialized():
            return
        backend = dist.get_backend(self.process_group)
        if backend != "nccl":
            raise RuntimeError(
                f"Distributed Muon requires NCCL backend for all-to-all, got: {backend}"
            )

    def all_gather_replicated_unit(
        self,
        *,
        local_shard: Tensor,
        shard_sizes: list[int],
        rank: int,
        world_size: int,
    ) -> Tensor:
        _validate_replicated_shard(local_shard, shard_sizes, rank, world_size)
        if (
            dist.get_rank(self.process_group) != rank
            or dist.get_world_size(self.process_group) != world_size
        ):
            raise ValueError("Replicated Muon process group does not match its layout")
        full = torch.empty(
            sum(shard_sizes), dtype=_COMM_DTYPE, device=local_shard.device
        )
        outputs = list(full.split(shard_sizes))  # type: ignore[no-untyped-call]
        dist.all_gather(
            outputs,
            local_shard.reshape(-1).to(_COMM_DTYPE).contiguous(),
            group=self.process_group,
        )
        return full

    def gather_shard_numels(
        self,
        local_numel: Tensor,
        world_size: int,
    ) -> list[int]:
        gathered = [torch.zeros_like(local_numel) for _ in range(world_size)]
        dist.all_gather(gathered, local_numel, group=self.process_group)
        return [int(x.item()) for x in gathered]

    def all_reduce_max(self, tensor: Tensor) -> None:
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX, group=self.process_group)

    def _all_to_all_single(
        self,
        recv_buffer: Tensor,
        send_buffer: Tensor,
        *,
        output_split_sizes: list[int],
        input_split_sizes: list[int],
    ) -> None:
        dist.all_to_all_single(
            recv_buffer,
            send_buffer,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=self.process_group,
        )

    def chunked_all_to_all(
        self,
        *,
        input_split_sizes: list[int],
        output_split_sizes: list[int],
        dtype: torch.dtype,
        device: torch.device,
        pack: Callable[[Tensor], None],
        dst_offsets: list[int] | None = None,
    ) -> Tensor:
        """NCCL chunked all-to-all: fresh send + recv per call, ``dst_offsets`` ignored."""
        del dst_offsets  # NCCL computes destination offsets internally.
        total_send = sum(input_split_sizes)
        total_recv = sum(output_split_sizes)
        send_buffer = torch.zeros(total_send, dtype=dtype, device=device)
        pack(send_buffer)
        recv_buffer = torch.zeros(total_recv, dtype=dtype, device=device)
        self._all_to_all_single(
            recv_buffer,
            send_buffer,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
        )
        return recv_buffer


class YcclAllToAllCommunicationBackend(NcclAllToAllCommunicationBackend):
    """YCCL-backed all-to-all communication with NCCL fallback semantics."""

    def __init__(
        self,
        process_group: dist.ProcessGroup | None = None,
        *,
        overlap_context: bool = False,
    ) -> None:
        super().__init__(process_group)
        self._overlap_context = overlap_context
        self._handle: Any | None = None
        self._src_buffer: Tensor | None = None
        self._dst_buffer: Tensor | None = None
        self._buffer_dtype: torch.dtype | None = None
        self._capacity_bytes = 0

    def make_overlap_transports(
        self,
    ) -> tuple["YcclAllToAllCommunicationBackend", "YcclAllToAllCommunicationBackend"]:
        # Handles own both registered buffers and native execution state.
        return (
            YcclAllToAllCommunicationBackend(self.process_group, overlap_context=True),
            YcclAllToAllCommunicationBackend(self.process_group, overlap_context=True),
        )

    def close(self) -> None:
        self._src_buffer = None
        self._dst_buffer = None
        self._handle = None
        self._buffer_dtype = None
        self._capacity_bytes = 0

    @staticmethod
    def is_available() -> bool:
        return _HAS_YCCL

    @property
    def has_pinned_a2a_buffers(self) -> bool:
        return True

    def flush_profiling_events(self) -> None:
        """Surface YCCL's internal profiling events into the PyTorch trace.

        ``process_profiling_events_on_stream()`` queues a host function on
        the current CUDA stream that, when reached, emits all profiling
        ranges YCCL accumulated since the last flush (one range per
        ``muon_all_to_all`` call: schedule, intra-IPC, inter-IB, etc.).
        Without this call YCCL records the events internally but never
        ships them to ``torch.profiler``, so the comm-stream looks empty
        in the trace.

        The flush is a no-op when ``enable_profiling()`` wasn't called
        or when YCCL hasn't been initialised yet.
        """
        if self._handle is None:
            return
        self._handle.process_profiling_events_on_stream()

    def validate_backend(self) -> None:
        super().validate_backend()
        if not _HAS_YCCL:
            raise RuntimeError(
                "YCCL backend requested but `yccl` is not available in this environment."
            )

    def initialize_buffers(
        self,
        *,
        max_numel: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        if dtype not in {torch.float32, torch.bfloat16}:
            return
        bytes_per_numel = 2 if dtype == torch.bfloat16 else 4
        self._ensure_buffers(
            dtype=dtype,
            device=device,
            required_bytes=max_numel * bytes_per_numel,
        )

    def _ensure_buffers(
        self, *, dtype: torch.dtype, device: torch.device, required_bytes: int
    ) -> None:
        required_bytes = max(1, required_bytes)
        needs_reinit = (
            self._handle is None
            or self._buffer_dtype != dtype
            or self._capacity_bytes < required_bytes
        )
        if not needs_reinit:
            return
        reason = (
            "handle is None"
            if self._handle is None
            else "dtype changed"
            if self._buffer_dtype != dtype
            else "capacity too small"
        )
        _log.info(
            "[YCCL rank=%d] _ensure_buffers: reinit (%s), required=%.2f MB, dtype=%s, prev_capacity=%.2f MB",
            dist.get_rank() if dist.is_initialized() else 0,
            reason,
            required_bytes / (1024 * 1024),
            dtype,
            self._capacity_bytes / (1024 * 1024),
        )
        process_group = self._get_process_group()
        rank = dist.get_rank() if dist.is_initialized() else 0
        self._handle = yccl.Handle(
            pg=process_group,
            inter_color=0,
            intra_color=rank,
            all_gather_stages=1,
        )
        if self._overlap_context:
            # CUDA may serialize host callbacks across streams. Blocking gather
            # and scatter callbacks can then wait on different peers forever.
            settings = self._handle.get_runtime_settings()
            settings.host_func_launcher = yccl.HostFuncLauncherType.THREAD_BASED
            self._handle.update_runtime_settings(settings)
        self._handle.enable_profiling()
        self._src_buffer = self._handle.add_muon_input_buffer(bytes=required_bytes)
        self._dst_buffer = self._handle.add_muon_output_buffer(bytes=required_bytes)
        self._buffer_dtype = dtype
        self._capacity_bytes = required_bytes

    def _get_process_group(self) -> dist.ProcessGroup:
        process_group = self.process_group
        if process_group is None:
            raise RuntimeError(
                "YCCL backend requires explicit process group from FSDP mesh."
            )
        return process_group

    def all_gather_replicated_unit(
        self,
        *,
        local_shard: Tensor,
        shard_sizes: list[int],
        rank: int,
        world_size: int,
    ) -> Tensor:
        _validate_replicated_shard(local_shard, shard_sizes, rank, world_size)
        if not _HAS_YCCL:
            raise RuntimeError("Replicated YCCL Muon requires a live yccl installation")
        group = self._get_process_group()
        if dist.get_rank(group) != rank or dist.get_world_size(group) != world_size:
            raise ValueError("Replicated Muon process group does not match its layout")
        full_numel = sum(shard_sizes)
        self._ensure_buffers(
            dtype=_COMM_DTYPE,
            device=local_shard.device,
            required_bytes=full_numel * 2,
        )
        assert self._handle is not None
        assert self._src_buffer is not None
        assert self._dst_buffer is not None
        local_numel = local_shard.numel()
        self._src_buffer.view(_COMM_DTYPE)[:local_numel].copy_(local_shard.reshape(-1))
        # Every peer reads the same source slice; send storage never scales by world size.
        sends = [
            yccl.SchemaSend(
                src_offset=0,
                num_bytes=local_numel * 2,
                dst_rank=dst,
                dst_offset=sum(shard_sizes[:rank]) * 2,
            )
            for dst in range(world_size)
        ]
        schema = yccl.Schema(sends=sends, recv_ranks=list(range(world_size)))
        self._handle.muon_all_to_all(self._src_buffer, self._dst_buffer, schema)
        return self._dst_buffer.view(_COMM_DTYPE)[:full_numel]

    def chunked_all_to_all(
        self,
        *,
        input_split_sizes: list[int],
        output_split_sizes: list[int],
        dtype: torch.dtype,
        device: torch.device,
        pack: Callable[[Tensor], None],
        dst_offsets: list[int] | None = None,
    ) -> Tensor:
        """Chunked all-to-all directly through YCCL's pre-allocated buffers.

        ``pack(src_view)`` writes the entire send payload into a view of
        the pinned ``_src_buffer`` (resized if too small). After the
        ``muon_all_to_all`` the function returns a view of the pinned
        ``_dst_buffer`` covering the received bytes. **The returned
        view aliases the pinned buffer and is invalidated by the next
        call into this backend** — consume it before issuing another
        all-to-all.

        ``dst_offsets`` may be precomputed by the caller from a static
        chunk plan (saves a per-call ``dist.all_gather`` of the split
        sizes). If ``None`` we fall back to the all-gather path.
        """
        if not _HAS_YCCL or dtype not in {torch.float32, torch.bfloat16}:
            raise RuntimeError(
                "YCCL chunked_all_to_all requires bf16 or fp32 and a "
                "live yccl installation."
            )
        _bpn = 2 if dtype == torch.bfloat16 else 4
        total_send = sum(input_split_sizes)
        total_recv = sum(output_split_sizes)
        self._ensure_buffers(
            dtype=dtype,
            device=device,
            required_bytes=max(total_send, total_recv, 1) * _bpn,
        )
        assert self._handle is not None
        assert self._src_buffer is not None
        assert self._dst_buffer is not None

        src_typed = self._src_buffer.view(dtype)
        pack(src_typed[:total_send])

        process_group = self._get_process_group()
        world_size = dist.get_world_size(process_group)
        rank = dist.get_rank(process_group)

        if dst_offsets is None:
            split_tensor = torch.tensor(
                input_split_sizes, device=device, dtype=torch.int64
            )
            gathered = [torch.zeros_like(split_tensor) for _ in range(world_size)]
            dist.all_gather(gathered, split_tensor, group=process_group)
            dst_offsets = [
                sum(int(gathered[src][d].item()) for src in range(rank))
                for d in range(world_size)
            ]

        src_offsets: list[int] = []
        running = 0
        for sz in input_split_sizes:
            src_offsets.append(running)
            running += sz

        sends = [
            yccl.SchemaSend(
                src_offset=src_offsets[d] * _bpn,
                num_bytes=input_split_sizes[d] * _bpn,
                dst_rank=d,
                dst_offset=dst_offsets[d] * _bpn,
            )
            for d in range(world_size)
        ]
        schema = yccl.Schema(sends=sends, recv_ranks=list(range(world_size)))
        try:
            self._handle.muon_all_to_all(self._src_buffer, self._dst_buffer, schema)
        except Exception as exc:
            raise RuntimeError(
                "YCCL chunked muon_all_to_all failed "
                f"(rank={rank}, world_size={world_size}, "
                f"total_send={total_send}, total_recv={total_recv})."
            ) from exc

        return self._dst_buffer.view(dtype)[:total_recv]


@attrs.define(slots=False)
class NcclBackendConfig:
    """Config for the NCCL all-to-all communication backend (default)."""

    type: ClassVar = "Nccl"

    def build(
        self,
        model: nn.Module | None,
        *,
        process_group: dist.ProcessGroup | None = None,
    ) -> NcclAllToAllCommunicationBackend:
        return NcclAllToAllCommunicationBackend(process_group=process_group)


@attrs.define(slots=False)
class YcclBackendConfig:
    """Config for the YCCL all-to-all communication backend."""

    type: ClassVar = "Yccl"

    def build(
        self,
        model: nn.Module | None,
        *,
        process_group: dist.ProcessGroup | None = None,
    ) -> YcclAllToAllCommunicationBackend:
        if not _HAS_YCCL:
            raise RuntimeError(
                "YCCL backend requested but `yccl` is not available in this environment."
            )
        if process_group is None:
            raise RuntimeError(
                "YcclBackendConfig requires a process_group "
                "(pass fsdp_mesh.get_group() via build_optimizers)."
            )
        return YcclAllToAllCommunicationBackend(process_group=process_group)


type CommunicationBackendConfig = NcclBackendConfig | YcclBackendConfig

configure_tagged_union(
    CommunicationBackendConfig,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
)
