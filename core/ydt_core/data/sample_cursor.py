from abc import ABC, abstractmethod
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ydt_core.data.sample import LMSample, Sample


class SampleSplitCursor[SampleT: Sample](ABC):
    @property
    @abstractmethod
    def size(self) -> int: ...
    @abstractmethod
    def pop(self, size: int) -> SampleT: ...
    @abstractmethod
    def skip(self, size: int) -> None: ...
    @abstractmethod
    def remainder(self) -> SampleT: ...


class LMSampleSplitCursor[SampleT: LMSample](SampleSplitCursor[SampleT]):
    def __init__(self, sample: SampleT):
        self._sample = sample
        self._offset = 0

    @property
    def _insert_bos(self) -> bool:
        return self._offset > 0 and self._sample.bos_id is not None

    @property
    def size(self) -> int:
        return self._sample.size - self._offset + int(self._insert_bos)

    def _validate_split_size(self, size: int) -> None:
        if size >= self.size:
            raise ValueError(
                f"Split size ({size}) must be less than sample size ({self.size})."
            )
        if size <= 0:
            raise ValueError(f"Split size={size} must be greater than 0.")

    def pop(self, size: int) -> SampleT:
        self._validate_split_size(size)
        prefix = self._take(size)
        self._offset += size - int(self._insert_bos)
        return prefix

    def skip(self, size: int) -> None:
        self._validate_split_size(size)
        self._offset += size - int(self._insert_bos)

    def remainder(self) -> SampleT:
        if self._offset == 0:
            return self._sample
        return self._take(self.size)

    def _take(self, size: int) -> SampleT:
        sample = self._sample
        start = self._offset
        bos_id = sample.bos_id if start else None
        target_start = start - int(bos_id is not None)
        end = target_start + size
        input_ids = sample.input_ids[start:end]
        if bos_id is not None:
            input_ids = torch.cat([torch.tensor([bos_id]), input_ids])
        return replace(
            sample,
            input_ids=input_ids,
            position_indices=(
                sample.position_indices[:size].clone()
                if start == 0
                else torch.arange(size)
            ),
            labels=(
                sample.labels[target_start:end] if sample.labels is not None else None
            ),
            loss_mask=(
                sample.loss_mask[target_start:end]
                if sample.loss_mask is not None
                else None
            ),
            per_token_loss_weights=(
                sample.per_token_loss_weights[target_start:end]
                if sample.per_token_loss_weights is not None
                else None
            ),
        )
