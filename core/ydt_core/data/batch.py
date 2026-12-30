# flake8: noqa: F722
import abc
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from typing import (
    Any,
    ClassVar,
    Generic,
    Protocol,
    Self,
    TypeVar,
    cast,
    runtime_checkable,
)

import torch
import torch.nn.functional as F  # noqa: N812
from beartype import beartype
from jaxtyping import Bool, Float, Int, Int32, Integer, jaxtyped
from torch.export import register_dataclass

from ydt_core.data.attention_mask import AttentionMask
from ydt_core.data.sample import LMSample, Sample
from ydt_core.distributed.parallel_dims import ParallelDims


def pad_first_dim_to_end(
    tensor_to_pad: torch.Tensor, size: int, pad_value: int = 0
) -> torch.Tensor:
    # F.pad applies padding arguments in reverse order: the first values correspond to the last dimension.
    # Therefore, to pad the first dimension, we must include additional zero-padding values for the trailing dimensions.
    pad = (0, 0) * (tensor_to_pad.ndim - 1) + (0, size)
    return F.pad(tensor_to_pad, pad=pad, value=pad_value)


@jaxtyped(typechecker=beartype)
@dataclass(init=False)
class SequenceData:
    DEVICE_FIELDS: ClassVar[tuple[str, ...]] = ("lengths", "offsets")

    lengths: Int32[torch.Tensor, " s"]
    offsets: Int32[torch.Tensor, " s+1"]
    max_length: int
    lengths_cpu: Int32[torch.Tensor, " s"]
    offsets_cpu: Int32[torch.Tensor, " s+1"]

    def __init__(
        self,
        lengths: Int32[torch.Tensor, " s"],
        offsets: Int32[torch.Tensor, " s+1"],
        max_length: int,
        lengths_cpu: Int32[torch.Tensor, " s"] | None = None,
        offsets_cpu: Int32[torch.Tensor, " s+1"] | None = None,
    ) -> None:
        self.lengths = lengths
        self.offsets = offsets
        self.max_length = max_length
        self.lengths_cpu = lengths.to("cpu") if lengths_cpu is None else lengths_cpu
        self.offsets_cpu = offsets.to("cpu") if offsets_cpu is None else offsets_cpu

    @classmethod
    def from_lengths(cls, lengths: Int32[torch.Tensor, " s"]) -> Self:
        return cls(
            lengths=lengths,
            offsets=F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0)),
            max_length=cast("int", lengths.max().item()),
        )

    def to(self, device: torch.device | str, non_blocking: bool = False) -> Self:
        return replace(
            self,
            **{
                key: value.to(device, non_blocking=non_blocking)
                for key in self.DEVICE_FIELDS
                if (value := getattr(self, key)) is not None
            },
        )

    def pin_memory(self) -> Self:
        return replace(
            self,
            **{
                key: value.pin_memory()
                for key in self.DEVICE_FIELDS
                if (value := getattr(self, key)) is not None
            },
        )

    def slice(self, start: int, end: int) -> Self:
        """Clip packed documents to [start, end) and rebase offsets to the first token."""
        offsets_cpu = self.offsets_cpu.tolist()
        first = bisect_right(offsets_cpu, start) - 1
        last = bisect_left(offsets_cpu, end)
        offsets = (self.offsets[first : last + 1] - start).clamp(0, end - start)
        local_offsets_cpu = (self.offsets_cpu[first : last + 1] - start).clamp(
            0, end - start
        )
        lengths_cpu = local_offsets_cpu.diff()
        return replace(
            self,
            lengths=offsets.diff(),
            offsets=offsets,
            max_length=int(lengths_cpu.max()),
            lengths_cpu=lengths_cpu,
            offsets_cpu=local_offsets_cpu,
        )

    def pad(self, padding_size: int) -> Self:
        if padding_size <= 0:
            return replace(self)
        return replace(
            self,
            lengths=F.pad(self.lengths, pad=(0, 1), value=padding_size),
            offsets=torch.cat([self.offsets, self.offsets[-1:] + padding_size]),
            max_length=max(self.max_length, padding_size),
            lengths_cpu=F.pad(self.lengths_cpu, pad=(0, 1), value=padding_size),
            offsets_cpu=torch.cat(
                [self.offsets_cpu, self.offsets_cpu[-1:] + padding_size]
            ),
        )


class CPData:
    CP_CHUNK_FIELDS: ClassVar[set[str]]

    def cp_split(self, cp_world_size: int) -> list[Self]:
        split_fields: dict[str, Sequence[Any]] = {}
        for field_name in self.CP_CHUNK_FIELDS:
            value = getattr(self, field_name)
            if value is None:
                split_value: Sequence[Any] = (None,) * cp_world_size
            elif isinstance(value, CPData):
                split_value = value.cp_split(cp_world_size)
            else:
                assert isinstance(value, torch.Tensor)
                assert value.size(0) % cp_world_size == 0
                split_value = torch.chunk(value, cp_world_size)
            split_fields[field_name] = split_value
        return [
            replace(
                self,  # type: ignore[type-var]
                **{
                    field_name: split_value[rank]
                    for field_name, split_value in split_fields.items()
                },
            )
            for rank in range(cp_world_size)
        ]


@dataclass(frozen=True, kw_only=True)
class SourceData(CPData):
    CP_CHUNK_FIELDS: ClassVar[set[str]] = {"target_source_indices"}

    sample_source_indices: list[int]
    source_tags: list[str]
    target_source_indices: Int[torch.Tensor, " t"] | None = None

    @classmethod
    def from_list_of_samples(cls, samples: Sequence[Sample]) -> Self:
        source_tags = assert_not_none(samples[0].source_tags)
        assert all(sample.source_tags == source_tags for sample in samples)
        for sample in samples:
            assert assert_not_none(sample.source_index) < len(source_tags)
        return cls(
            sample_source_indices=[
                assert_not_none(sample.source_index) for sample in samples
            ],
            source_tags=source_tags,
            target_source_indices=(
                torch.cat(
                    [
                        torch.full(
                            (sample.target_size,),
                            fill_value=assert_not_none(sample.source_index),
                        )
                        for sample in samples
                    ]
                )
                if any(sample.labels is not None for sample in samples)
                else None
            ),
        )

    def to(self, device: torch.device | str, non_blocking: bool = False) -> Self:
        return replace(
            self,
            target_source_indices=(
                self.target_source_indices.to(device, non_blocking=non_blocking)
                if self.target_source_indices is not None
                else None
            ),
        )

    def pin_memory(self) -> Self:
        return replace(
            self,
            target_source_indices=(
                self.target_source_indices.pin_memory()
                if self.target_source_indices is not None
                else None
            ),
        )

    def pad(self, padding_size: int) -> Self:
        return replace(
            self,
            target_source_indices=(
                F.pad(self.target_source_indices, pad=(0, padding_size))
                if self.target_source_indices is not None
                else None
            ),
        )


@runtime_checkable
class Batch(Protocol):
    size: int
    padding_size: int
    sample_indices: list[int]
    sample_sizes: list[int]
    masked_target_size: int | None
    source_data: SourceData | None

    @property
    def padded_size(self) -> int: ...

    def to(self, device: torch.device | str, non_blocking: bool = False) -> Self: ...
    def pin_memory(self) -> Self: ...
    def pad(self, size: int) -> Self: ...


@dataclass(kw_only=True)
class BatchBase(Batch):
    size: int
    padding_size: int = 0
    sample_indices: list[int]
    sample_sizes: list[int]
    masked_target_size: int | None = None
    source_data: SourceData | None = None

    @property
    def padded_size(self) -> int:
        return self.size + self.padding_size

    DEVICE_FIELDS: ClassVar[tuple[str, ...]]

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, BatchBase) and all(
            (
                torch.allclose(v1, v2)
                if isinstance(v1, torch.Tensor) and isinstance(v2, torch.Tensor)
                else v1 == v2
            )
            for v1, v2 in zip(
                asdict(self).values(), asdict(other).values(), strict=True
            )
        )

    __hash__ = object.__hash__

    def to(self, device: torch.device | str, non_blocking: bool = False) -> Self:
        return replace(
            self,
            **{
                key: value.to(device, non_blocking=non_blocking)
                for key in self.DEVICE_FIELDS
                if (value := getattr(self, key)) is not None
            },
        )

    def pin_memory(self) -> Self:
        return replace(
            self,
            **{
                key: value.pin_memory()
                for key in self.DEVICE_FIELDS
                if (value := getattr(self, key)) is not None
            },
        )


@dataclass(kw_only=True)
class CPBatch(BatchBase, CPData):
    CP_CHUNK_FIELDS: ClassVar[set[str]]

    def cp_split(self, cp_world_size: int) -> list[Self]:
        assert self.padded_size % cp_world_size == 0, (
            f"batch.padded_size ({self.padded_size}) should be"
            f" divisible by cp_world_size ({cp_world_size})."
        )
        return super().cp_split(cp_world_size)


SampleT_co = TypeVar("SampleT_co", bound=LMSample, covariant=True)


@jaxtyped(typechecker=beartype)
@dataclass(kw_only=True, eq=False)
class LMBatchBase(CPBatch, abc.ABC, Generic[SampleT_co]):  # noqa: UP046
    """Represents a batch of LMSamples."""

    DEVICE_FIELDS: ClassVar[tuple[str, ...]] = (
        "input_ids",
        "position_indices",
        "sequence_data",
        "padding_mask",
        "labels",
        "loss_mask",
        "per_token_loss_weights",
        "routed_expert_ids",
        "replay_token_mask",
        "source_data",
    )
    CP_CHUNK_FIELDS: ClassVar[set[str]] = {
        "input_ids",
        "position_indices",
        "padding_mask",
        "labels",
        "loss_mask",
        "per_token_loss_weights",
        "routed_expert_ids",
        "replay_token_mask",
        "source_data",
    }

    input_ids: Int[torch.Tensor, " t"]
    position_indices: Int[torch.Tensor, " t"]
    max_position_idx: int
    sequence_data: SequenceData
    padding_mask: Bool[torch.Tensor, " t"] | None = None
    labels: Int[torch.Tensor, " t"] | None = None
    loss_mask: Bool[torch.Tensor, " t"] | None = None
    per_token_loss_weights: Float[torch.Tensor, " t"] | None = None
    routed_expert_ids: Integer[torch.Tensor, "t num_moe_layers top_k"] | None = None
    replay_token_mask: Bool[torch.Tensor, " t"] | None = None
    # Built on the execution device after padding and CP splitting.
    attention_mask: AttentionMask | None = None

    @classmethod
    @abc.abstractmethod
    def from_list_of_samples(cls, samples: Sequence[SampleT_co]) -> Self: ...

    def pad(self, size: int) -> Self:
        assert size >= self.padded_size
        padding_size = size - self.padded_size
        return replace(
            self,
            padding_size=padding_size + self.padding_size,
            input_ids=F.pad(self.input_ids, pad=(0, padding_size)),
            position_indices=F.pad(
                self.position_indices,
                pad=(*((0, 0) * (self.position_indices.ndim - 1)), 0, padding_size),
            ),
            max_position_idx=self.max_position_idx,
            sequence_data=self.sequence_data.pad(padding_size),
            padding_mask=F.pad(
                (
                    self.padding_mask
                    if self.padding_mask is not None
                    else torch.zeros(
                        self.size, dtype=torch.bool, device=self.input_ids.device
                    )
                ),
                pad=(0, padding_size),
                value=True,
            ),
            labels=(
                F.pad(self.labels, pad=(0, padding_size))
                if self.labels is not None
                else None
            ),
            loss_mask=F.pad(
                (
                    self.loss_mask
                    if self.loss_mask is not None
                    else torch.ones(
                        self.size, dtype=torch.bool, device=self.input_ids.device
                    )
                ),
                pad=(0, padding_size),
                value=False,
            ),
            per_token_loss_weights=(
                F.pad(self.per_token_loss_weights, pad=(0, padding_size))
                if self.per_token_loss_weights is not None
                else None
            ),
            routed_expert_ids=(
                pad_first_dim_to_end(self.routed_expert_ids, padding_size)
                if self.routed_expert_ids is not None and padding_size
                else self.routed_expert_ids
            ),
            replay_token_mask=(
                pad_first_dim_to_end(self.replay_token_mask, padding_size)
                if self.replay_token_mask is not None and padding_size
                else self.replay_token_mask
            ),
            source_data=(
                self.source_data.pad(padding_size)
                if self.source_data is not None
                else None
            ),
        )


@jaxtyped(typechecker=beartype)
@dataclass(kw_only=True, eq=False)
class LMBatch(LMBatchBase[LMSample]):
    position_indices: Int[torch.Tensor, " t"] | Int[torch.Tensor, "t 3"]

    @classmethod
    def from_list_of_samples(cls, samples: Sequence[LMSample]) -> Self:
        batch = cls(
            size=sum(sample.size for sample in samples),
            input_ids=torch.cat([sample.input_ids for sample in samples]),
            position_indices=(
                position_indices := torch.cat(
                    [sample.position_indices for sample in samples]
                )
            ),
            max_position_idx=cast("int", position_indices.max().item()),
            sequence_data=SequenceData.from_lengths(
                torch.tensor(
                    [len(sample.input_ids) for sample in samples], dtype=torch.int32
                )
            ),
            labels=(
                torch.cat([assert_not_none(sample.labels) for sample in samples])
                if any(sample.labels is not None for sample in samples)
                else None
            ),
            loss_mask=(
                torch.cat([assert_not_none(sample.loss_mask) for sample in samples])
                if any(sample.loss_mask is not None for sample in samples)
                else None
            ),
            masked_target_size=(
                sum(sample.masked_target_size for sample in samples)
                if any(sample.labels is not None for sample in samples)
                else None
            ),
            per_token_loss_weights=(
                torch.cat(
                    [
                        (
                            sample.per_token_loss_weights
                            if sample.per_token_loss_weights is not None
                            else torch.ones(sample.target_size, dtype=torch.float)
                        )
                        for sample in samples
                    ]
                )
                if any(sample.per_token_loss_weights is not None for sample in samples)
                else None
            ),
            sample_indices=[sample.index for sample in samples],
            sample_sizes=[sample.size for sample in samples],
            source_data=(
                SourceData.from_list_of_samples(samples)
                if any(sample.source_index is not None for sample in samples)
                else None
            ),
        )
        return batch


register_dataclass(
    SequenceData, serialized_type_name="ydt_core.data.batch.SequenceData"
)
register_dataclass(SourceData, serialized_type_name="ydt_core.data.batch.SourceData")
register_dataclass(LMBatch, serialized_type_name="ydt_core.data.batch.LMBatch")


class ResettableIterator[T](Protocol, Iterator[T]):
    def reset(self) -> None: ...


class StatefulIterable[T](Protocol, Iterable[T]):
    def state_dict(self) -> dict[str, Any]: ...
    def load_state_dict(self, state_dict: dict[str, Any]) -> None: ...
    def __iter__(self) -> ResettableIterator[T]: ...
    def close(self) -> None: ...


class BatchIterableConfigBase[BatchT: Batch](Protocol):
    def build_iterable(
        self,
        *,
        prefetch_scale_factor: int = 1,
        parallel_dims: ParallelDims | None = None,
    ) -> StatefulIterable[BatchT]: ...

    @property
    def source_tags(self) -> list[str] | None: ...

    @property
    def max_sample_size(self) -> int | None: ...

    @property
    def max_batch_size(self) -> int | None: ...


def assert_not_none[T](value: T | None) -> T:
    assert value is not None
    return value
