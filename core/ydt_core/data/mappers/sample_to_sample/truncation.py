from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal

import attrs
import tyro

from ydt_core.data.mappers import MapperConfigProtocol, MapperProtocol
from ydt_core.data.sample import LMSample
from ydt_core.nn.modules import replace_if_missing

if TYPE_CHECKING:
    from ydt_core.data.dataloader import DataLoaderConfigBase


@attrs.define(slots=False)
class TruncationConfig[SampleT: LMSample](MapperConfigProtocol[SampleT, SampleT]):
    max_length: int | None = attrs.field(default=tyro.MISSING)
    truncation_side: Literal["right", "left"] = attrs.field(
        default="right", validator=attrs.validators.in_(("right", "left"))
    )

    @max_length.validator
    def validate_max_length(
        self, attribute: "attrs.Attribute[int | None]", value: int | None
    ) -> None:
        if value is not tyro.MISSING and value is not None and value < 1:
            raise ValueError("max_length must be at least 1")

    def build_map_fn(self) -> "TruncationMapper[SampleT]":
        return TruncationMapper(self)


def fill_truncation_defaults[ConfigT: TruncationConfig[Any]](
    truncation: ConfigT | None,
    self: "DataLoaderConfigBase[Any, Any]",
) -> ConfigT | None:
    if truncation is None:
        return None
    if truncation.max_length is tyro.MISSING:
        max_length = self.max_sample_size
        if max_length is None or max_length is tyro.MISSING:
            raise ValueError(
                "Truncation requires dataloader.max_sample_size; specify max_length"
            )
        truncation = replace_if_missing(truncation, max_length=max_length)
    return truncation


class TruncationMapper[SampleT: LMSample](MapperProtocol[SampleT, SampleT]):
    def __init__(self, config: TruncationConfig[SampleT]):
        if config.max_length is tyro.MISSING:
            raise ValueError("Truncation max_length must be resolved by the dataloader")
        self.config = config

    def __call__(self, sample: SampleT) -> SampleT:
        max_length = self.config.max_length
        if max_length is not None and sample.size > max_length:
            start = (
                0
                if self.config.truncation_side == "right"
                else sample.size - max_length
            )
            sample = self._truncate(sample, start, start + max_length)
        assert sample.masked_target_size > 0, "Sample has no trainable tokens"
        return sample

    def _truncate(self, sample: SampleT, start: int, stop: int) -> SampleT:
        """Slice aligned sample fields and rebase positions to the retained span."""
        return replace(
            sample,
            input_ids=sample.input_ids[start:stop],
            position_indices=sample.position_indices[start:stop] - start,
            labels=sample.labels[start:stop] if sample.labels is not None else None,
            loss_mask=sample.loss_mask[start:stop]
            if sample.loss_mask is not None
            else None,
            per_token_loss_weights=(
                sample.per_token_loss_weights[start:stop]
                if sample.per_token_loss_weights is not None
                else None
            ),
        )
