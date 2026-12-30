from __future__ import annotations

import dataclasses
from collections import defaultdict
from math import prod
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from ydt_core.experimental.optim.optimizers2d.param import Optimizer2DParam

from .planning import Stage, required_a2a_numel

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping

    from ydt_core.experimental.optim.optimizers2d.communication_backend import (
        DistributedAllToAllCommunicationBackend,
    )

    from .computation_unit import ComputationUnit, MuonStepParams
    from .computation_unit_list import ComputationUnitList


@dataclasses.dataclass(frozen=True)
class UnitUpdate:
    unit: ComputationUnit
    local_offset: int
    tensor: Tensor


@dataclasses.dataclass
class _PipelineSlot:
    input_buffers: dict[torch.dtype, Tensor] = dataclasses.field(default_factory=dict)
    output_buffers: dict[torch.dtype, Tensor] = dataclasses.field(default_factory=dict)
    input_consumed: torch.cuda.Event | None = None
    output_consumed: torch.cuda.Event | None = None


class ComputationBackend:
    """Common serial and bounded-overlap executor for Muon computation groups.

    Serial yielded updates must be applied before advancing: pinned transports
    reuse received storage. Overlap applies on scatter before its next exchange.
    """

    def __init__(
        self,
        transport: DistributedAllToAllCommunicationBackend,
        *,
        rank: int,
        world_size: int,
        overlap: bool = False,
    ) -> None:
        self.transport = transport
        self.rank = rank
        self.world_size = world_size
        self.stages: list[Stage] = []
        self._units: ComputationUnitList | None = None
        self.overlap = overlap
        self.gather_transport = transport
        self.scatter_transport = transport
        self.gather_stream: torch.cuda.Stream | None = None
        self.scatter_stream: torch.cuda.Stream | None = None
        self._completion_event: torch.cuda.Event | None = None
        self._workspace_numel = 0
        self._pipeline_slots = (_PipelineSlot(), _PipelineSlot())

    def prepare(
        self, units: ComputationUnitList, device: torch.device, *, groups: list[Stage]
    ) -> None:
        if self._units is not None:
            self._reset()
        self.stages = groups
        self._units = units
        self._workspace_numel = max(
            (
                sum(
                    units.units[index].numel
                    for position, index in enumerate(stage.unit_indices)
                    if stage.owner_ranks[position] == self.rank
                )
                for stage in groups
            ),
            default=0,
        )
        self._pipeline_slots = (_PipelineSlot(), _PipelineSlot())
        if self.overlap and device.type == "cuda":
            self.gather_stream = torch.cuda.Stream(device=device)  # type: ignore[no-untyped-call]
            self.scatter_stream = torch.cuda.Stream(device=device)  # type: ignore[no-untyped-call]
            if self.world_size > 1:
                self.gather_transport, self.scatter_transport = (
                    self.transport.make_overlap_transports()
                )
        if self.world_size > 1:
            transports = (
                (self.gather_transport, self.scatter_transport)
                if self.gather_stream is not None
                else (self.transport,)
            )
            for transport in dict.fromkeys(transports):
                transport.initialize_buffers(
                    max_numel=required_a2a_numel(self.stages),
                    dtype=torch.bfloat16,
                    device=device,
                )
        if device.type == "cuda":
            self._completion_event = torch.cuda.current_stream(device).record_event()

    def _reset(self) -> None:
        if self._completion_event is not None:
            self._completion_event.synchronize()
        for stream in (self.gather_stream, self.scatter_stream):
            if stream is not None:
                stream.synchronize()
        for transport in dict.fromkeys(
            (self.transport, self.gather_transport, self.scatter_transport)
        ):
            transport.close()
        self._pipeline_slots = (_PipelineSlot(), _PipelineSlot())
        self._units = None
        self.gather_stream = self.scatter_stream = None
        self._completion_event = None

    def _copy(
        self, destinations: list[Tensor], sources: list[Tensor], *, batched: bool
    ) -> None:
        if not destinations:
            return
        if batched:
            torch._foreach_copy_(destinations, sources)
        else:
            for destination, source in zip(destinations, sources, strict=True):
                destination.copy_(source)

    def _materialise(
        self,
        units: ComputationUnitList,
        stage: Stage,
        parts: list[list[Tensor] | None],
        *,
        buffers: dict[torch.dtype, Tensor] | None = None,
    ) -> dict[int, Tensor]:
        inputs = {}
        destinations = []
        sources = []
        buffer_offsets: dict[torch.dtype, int] = defaultdict(int)
        for position, index in enumerate(stage.unit_indices):
            if stage.owner_ranks[position] != self.rank:
                continue
            unit = units.units[index]
            received = parts[position]
            if received is None or sum(part.numel() for part in received) != unit.numel:
                raise ValueError(
                    f"Incomplete input for computation unit {unit.param_name}"
                )
            # This storage survives the next collective even on a pinned transport.
            reference = next(part for part in received if part.numel())
            if buffers is None:
                full = torch.empty(
                    unit.shape, device=reference.device, dtype=reference.dtype
                )
            else:
                full = self._workspace_view(
                    buffers, reference, unit.shape, buffer_offsets[reference.dtype]
                )
                buffer_offsets[reference.dtype] += unit.numel
            offset = 0
            for part in received:
                if part.numel():
                    destinations.append(full.view(-1).narrow(0, offset, part.numel()))
                    sources.append(part)
                    offset += part.numel()
            inputs[position] = full
        self._copy(destinations, sources, batched=stage.use_batched_buffer_copies)
        return inputs

    def _compute(
        self,
        units: ComputationUnitList,
        stage: Stage,
        inputs: dict[int, Tensor],
        step: MuonStepParams,
    ) -> list[Tensor | None]:
        updates: list[Tensor | None] = [None] * stage.num_units
        outputs: dict[int, dict[str, Tensor]] = {}
        output_order: dict[int, tuple[str, ...]] = {}
        buckets = defaultdict(list)
        for position, full_input in inputs.items():
            unit = units.units[stage.unit_indices[position]]
            matrices = unit.transform(full_input)
            output_order[position] = tuple(matrices)
            outputs[position] = {}
            for key, matrix in matrices.items():
                if not matrix.can_use_batched_operation:
                    outputs[position][key] = unit.compute(matrix, step)
                    continue
                m, n = matrix.tensor.shape[-2:]
                transpose = stage.merge_transposed_ns_shapes and m > n
                shape = (n, m) if transpose else (m, n)
                bucket_key = (*unit.batch_key(matrix, step), *shape)
                buckets[bucket_key].append((position, key, matrix, transpose))

        for entries in buckets.values():
            tensors = [
                matrix.tensor.transpose(-2, -1) if transpose else matrix.tensor
                for _, _, matrix, transpose in entries
            ]
            first = tensors[0]
            batch = torch.empty(
                (sum(t.shape[0] for t in tensors), *first.shape[-2:]),
                dtype=first.dtype,
                device=first.device,
            )
            offset = 0
            destinations = []
            for tensor in tensors:
                destinations.append(batch[offset : offset + tensor.shape[0]])
                offset += tensor.shape[0]
            self._copy(destinations, tensors, batched=stage.use_batched_buffer_copies)
            position = entries[0][0]
            unit = units.units[stage.unit_indices[position]]
            computed = unit.compute(
                Optimizer2DParam(batch, can_use_batched_operation=True), step
            )
            offset = 0
            destinations, sources = [], []
            for position, key, matrix, transpose in entries:
                count = matrix.tensor.shape[0]
                result = computed[offset : offset + count]
                offset += count
                if transpose:
                    restored = torch.empty_like(matrix.tensor)
                    destinations.append(restored)
                    sources.append(result.transpose(-2, -1))
                    result = restored
                outputs[position][key] = result
            self._copy(destinations, sources, batched=stage.use_batched_buffer_copies)

        for position, named_outputs in outputs.items():
            unit = units.units[stage.unit_indices[position]]
            updates[position] = unit.inverse(
                {key: named_outputs[key] for key in output_order[position]}
            )
        return updates

    def _workspace_view(
        self,
        buffers: dict[torch.dtype, Tensor],
        reference: Tensor,
        shape: tuple[int, ...],
        offset: int,
    ) -> Tensor:
        """Return a view of one persistent per-dtype slot slab."""
        storage = buffers.get(reference.dtype)
        if storage is None:
            storage = torch.empty(
                self._workspace_numel, dtype=reference.dtype, device=reference.device
            )
            buffers[reference.dtype] = storage
        return storage.narrow(0, offset, prod(shape)).view(shape)

    def _gather_inputs(
        self,
        units: ComputationUnitList,
        stage: Stage,
        prepared_inputs: Mapping[Tensor, Tensor],
        transport: DistributedAllToAllCommunicationBackend,
        *,
        buffers: dict[torch.dtype, Tensor] | None = None,
    ) -> dict[int, Tensor]:
        local_shards = [
            prepared_inputs[units.units[index].param]
            .reshape(-1)
            .narrow(0, offset, size)
            for index, offset, size in zip(
                stage.unit_indices, stage.local_offsets, stage.local_sizes, strict=True
            )
        ]
        parts: list[list[Tensor] | None]
        if self.world_size == 1:
            parts = [[shard] for shard in local_shards]
        else:
            _, parts = transport.gather_units(
                local_shards=local_shards,
                shard_sizes=stage.chunk_shard_sizes,
                owner_ranks=stage.owner_ranks,
                unit_shapes=stage.chunk_shapes,
                rank=self.rank,
                world_size=self.world_size,
                dst_offsets=stage.gather_dst_offsets,
                use_batched_buffer_copies=stage.use_batched_buffer_copies,
            )
        return self._materialise(units, stage, parts, buffers=buffers)

    def _scatter_updates(
        self,
        units: ComputationUnitList,
        stage: Stage,
        full_updates: list[Tensor | None],
        transport: DistributedAllToAllCommunicationBackend,
    ) -> list[UnitUpdate]:
        if self.world_size == 1:
            shards = []
            for update in full_updates:
                assert update is not None
                shards.append(update.reshape(-1))
        else:
            _, shards = transport.scatter_units(
                unit_updates=full_updates,
                shard_sizes=stage.chunk_shard_sizes,
                owner_ranks=stage.owner_ranks,
                rank=self.rank,
                world_size=self.world_size,
                dst_offsets=stage.scatter_dst_offsets,
                use_batched_buffer_copies=stage.use_batched_buffer_copies,
            )
        return [
            UnitUpdate(units.units[index], offset, shard)
            for index, offset, shard in zip(
                stage.unit_indices, stage.local_offsets, shards, strict=True
            )
        ]

    def _stage_outputs(
        self,
        stage: Stage,
        full_updates: list[Tensor | None],
        buffers: dict[torch.dtype, Tensor],
    ) -> list[Tensor | None]:
        """Keep dynamic NS temporaries on main; scatter only sees slot storage."""
        staged: list[Tensor | None] = [None] * len(full_updates)
        buffer_offsets: dict[torch.dtype, int] = defaultdict(int)
        destinations, sources = [], []
        for position, update in enumerate(full_updates):
            if update is None:
                continue
            destination = self._workspace_view(
                buffers, update, tuple(update.shape), buffer_offsets[update.dtype]
            )
            buffer_offsets[update.dtype] += update.numel()
            staged[position] = destination
            destinations.append(destination)
            sources.append(update)
        self._copy(destinations, sources, batched=stage.use_batched_buffer_copies)
        return staged

    def execute(
        self,
        units: ComputationUnitList,
        prepared_inputs: Mapping[Tensor, Tensor],
        step: MuonStepParams,
    ) -> Generator[list[UnitUpdate], None, None]:
        if units is not self._units:
            raise ValueError("Backend must be prepared for this computation unit list")
        try:
            for stage in self.stages:
                if not stage.unit_indices:
                    continue
                inputs = self._gather_inputs(
                    units, stage, prepared_inputs, self.transport
                )
                full_updates = self._compute(units, stage, inputs, step)
                del inputs
                yield self._scatter_updates(units, stage, full_updates, self.transport)
                del full_updates
        finally:
            self.transport.flush_profiling_events()
            if self._completion_event is not None:
                self._completion_event = torch.cuda.current_stream(
                    self._completion_event.device
                ).record_event()

    def _run_serial(
        self,
        units: ComputationUnitList,
        prepared_inputs: Mapping[Tensor, Tensor],
        step: MuonStepParams,
        apply: Callable[[list[UnitUpdate], MuonStepParams], None],
    ) -> None:
        try:
            for updates in self.execute(units, prepared_inputs, step):
                apply(updates, step)
        finally:
            # Include consumer apply, also on exceptions.
            if self._completion_event is not None:
                self._completion_event = torch.cuda.current_stream(
                    self._completion_event.device
                ).record_event()

    def _enqueue_gather(
        self,
        units: ComputationUnitList,
        stage: Stage,
        prepared_inputs: Mapping[Tensor, Tensor],
        slot: _PipelineSlot,
    ) -> tuple[dict[int, Tensor], torch.cuda.Event]:
        gather = self.gather_stream
        assert gather is not None
        with (
            torch.cuda.stream(gather),
            torch.profiler.record_function("muon/gather"),
        ):
            if slot.input_consumed is not None:
                gather.wait_event(slot.input_consumed)
            inputs = self._gather_inputs(
                units,
                stage,
                prepared_inputs,
                self.gather_transport,
                buffers=slot.input_buffers,
            )
            ready = gather.record_event()
        return inputs, ready

    def _enqueue_compute(
        self,
        units: ComputationUnitList,
        stage: Stage,
        inputs: dict[int, Tensor],
        step: MuonStepParams,
        slot: _PipelineSlot,
        ready: torch.cuda.Event,
    ) -> tuple[list[Tensor | None], torch.cuda.Event]:
        scatter = self.scatter_stream
        assert scatter is not None
        main = torch.cuda.current_stream(scatter.device)
        main.wait_event(ready)
        with torch.profiler.record_function("muon/ns"):
            # Persistent slabs are bounded; registration also protects re-prepare.
            for tensor in inputs.values():
                tensor.record_stream(main)
            full_updates = self._compute(units, stage, inputs, step)
            if slot.output_consumed is not None:
                main.wait_event(slot.output_consumed)
            staged = self._stage_outputs(stage, full_updates, slot.output_buffers)
            for tensor in staged:
                if tensor is not None:
                    tensor.record_stream(scatter)
            computed = main.record_event()
            # Include staging: a custom computation may return an input alias.
            slot.input_consumed = computed
        return staged, computed

    def _enqueue_scatter(
        self,
        units: ComputationUnitList,
        stage: Stage,
        full_updates: list[Tensor | None],
        step: MuonStepParams,
        apply: Callable[[list[UnitUpdate], MuonStepParams], None],
        slot: _PipelineSlot,
        computed: torch.cuda.Event,
    ) -> None:
        scatter = self.scatter_stream
        assert scatter is not None
        with (
            torch.cuda.stream(scatter),
            torch.profiler.record_function("muon/scatter"),
        ):
            scatter.wait_event(computed)
            updates = self._scatter_updates(
                units, stage, full_updates, self.scatter_transport
            )
            apply(updates, step)
            slot.output_consumed = scatter.record_event()

    def run(
        self,
        units: ComputationUnitList,
        prepared_inputs: Mapping[Tensor, Tensor],
        step: MuonStepParams,
        apply: Callable[[list[UnitUpdate], MuonStepParams], None],
    ) -> None:
        """Enqueue each group's gather, NS and scatter with two bounded slots."""
        if units is not self._units:
            raise ValueError("Backend must be prepared for this computation unit list")
        gather = self.gather_stream
        scatter = self.scatter_stream
        if gather is None or scatter is None:
            self._run_serial(units, prepared_inputs, step, apply)
            return
        main = torch.cuda.current_stream(gather.device)
        gather.wait_stream(main)
        scatter.wait_stream(main)
        for tensor in prepared_inputs.values():
            tensor.record_stream(gather)
        stages = [stage for stage in self.stages if stage.unit_indices]
        try:
            if not stages:
                return
            slots = self._pipeline_slots
            inputs, ready = self._enqueue_gather(
                units, stages[0], prepared_inputs, slots[0]
            )
            for index, stage in enumerate(stages):
                slot = slots[index % len(slots)]
                full_updates, computed = self._enqueue_compute(
                    units, stage, inputs, step, slot, ready
                )
                if index + 1 < len(stages):
                    inputs, ready = self._enqueue_gather(
                        units,
                        stages[index + 1],
                        prepared_inputs,
                        slots[(index + 1) % len(slots)],
                    )
                self._enqueue_scatter(
                    units, stage, full_updates, step, apply, slot, computed
                )
                del full_updates
        finally:
            # Covers next forward, zero_grad, checkpointing and exceptional exits.
            main.wait_stream(gather)
            main.wait_stream(scatter)
            self.gather_transport.flush_profiling_events()
            if self.scatter_transport is not self.gather_transport:
                self.scatter_transport.flush_profiling_events()
            self._completion_event = main.record_event()


class ReplicatedComputationBackend(ComputationBackend):
    """Serial full-parameter all-gather and replicated NS, bounded to one unit."""

    def prepare(
        self, units: ComputationUnitList, device: torch.device, *, groups: list[Stage]
    ) -> None:
        if not 0 <= self.rank < self.world_size:
            raise ValueError("Replicated Muon rank must be within world_size")
        if self.overlap:
            raise ValueError("Replicated Muon does not support overlap")
        groups = []
        for index, unit in enumerate(units):
            layout = units.layouts[unit.param]
            if unit.flat_start != 0 or unit.flat_end != layout.global_numel:
                raise ValueError("Replicated Muon requires whole-parameter units")
            sizes = list(layout.shard_sizes)
            if (
                unit.numel <= 0
                or len(sizes) != self.world_size
                or any(size < 0 for size in sizes)
                or sum(sizes) != unit.numel
                or prod(unit.shape) != unit.numel
            ):
                raise ValueError("Invalid replicated Muon parameter layout")
            groups.append(
                Stage(
                    stage_idx=index,
                    unit_indices=[index],
                    owner_ranks=[self.rank],
                    chunk_shapes=[unit.shape],
                    chunk_shard_sizes=[sizes],
                    local_offsets=[0],
                    local_sizes=[sizes[self.rank]],
                    gather_dst_offsets=None,
                    scatter_dst_offsets=None,
                )
            )
        super().prepare(units, device, groups=groups)

    def _gather_inputs(
        self,
        units: ComputationUnitList,
        stage: Stage,
        prepared_inputs: Mapping[Tensor, Tensor],
        transport: DistributedAllToAllCommunicationBackend,
        *,
        buffers: dict[torch.dtype, Tensor] | None = None,
    ) -> dict[int, Tensor]:
        unit = units.units[stage.unit_indices[0]]
        local = prepared_inputs[unit.param].reshape(-1)
        full = (
            local
            if self.world_size == 1
            else transport.all_gather_replicated_unit(
                local_shard=local,
                shard_sizes=stage.chunk_shard_sizes[0],
                rank=self.rank,
                world_size=self.world_size,
            )
        )
        return {0: full.view(unit.shape)}

    def _scatter_updates(
        self,
        units: ComputationUnitList,
        stage: Stage,
        full_updates: list[Tensor | None],
        transport: DistributedAllToAllCommunicationBackend,
    ) -> list[UnitUpdate]:
        update = full_updates[0]
        assert update is not None
        sizes = stage.chunk_shard_sizes[0]
        local = update.reshape(-1).narrow(0, sum(sizes[: self.rank]), sizes[self.rank])
        return [UnitUpdate(units.units[stage.unit_indices[0]], 0, local)]
