"""Adapt CPU batch metadata to model MFU and execution HFU counts."""

import copy
import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from ydt_core.data.batch import Batch
from ydt_core.distributed.activation_checkpointing import ActivationCheckpointingConfig
from ydt_core.nn.flops import (
    DEFAULT_PRECISION,
    FlopCount,
    FlopPrecision,
    PrecisionFlops,
)
from ydt_core.nn.modules import ModuleConfigBase

logger = logging.getLogger(__name__)


def equivalent_peak_flops(
    count: PrecisionFlops, peaks: Mapping[str, int | None]
) -> float | None:
    """Use F_total/sum(F_dtype/P_dtype) so existing timers emit mixed-precision HFU.

    Raw TFLOP/s still uses F_total. A nonempty bucket without a known peak
    suppresses aggregate HFU; it must never disappear from the numerator.
    """
    seconds = 0.0
    for dtype in ("fp8", "bf16"):
        work = getattr(count, dtype)
        if not work:
            continue
        peak = peaks.get(dtype)
        if peak is None or peak <= 0:
            return None
        seconds += work / peak
    return count.total / seconds if seconds else peaks.get("bf16")


class TrainingFlopsCounter[BatchT: Batch]:
    """Sum recursive config costs for separate accumulation microbatches.

    This adapter owns no module formulas or model registry. Configs compose
    their children's contraction counts. It uses CPU metadata only; unsupported
    graphs disable model MFU once without disrupting training. Missing execution
    or replay recipes disable HFU independently; valid model MFU remains available.

    A private config snapshot fixes the graph for the counter's lifetime;
    rebuild the counter when reconfiguring the model. Token loss weights do not
    change matrix shapes. Each accumulation microbatch contributes its own model
    and recomputation work, including padding sequences.
    """

    def __init__(
        self,
        config: ModuleConfigBase[Any, BatchT],
        *,
        trainable_params_regex: str | None = None,
        activation_checkpointing: ActivationCheckpointingConfig | None = None,
        pipeline_parallel: bool = False,
        precision: FlopPrecision = DEFAULT_PRECISION,
    ) -> None:
        self.config = config
        self.activation_checkpointing = activation_checkpointing
        self.precision = precision
        self.reason: str | None = None
        self.hardware_reason: str | None = None
        self._model_only_precision = False
        if trainable_params_regex is not None:
            self._disable(
                NotImplementedError(
                    "frozen-parameter graphs need explicit gradient propagation"
                )
            )
        else:
            if pipeline_parallel:
                self._disable_hardware(
                    NotImplementedError(
                        "Pipeline recomputation needs schedule accounting"
                    )
                )
            try:
                self.config = copy.deepcopy(config)
                self.activation_checkpointing = copy.deepcopy(activation_checkpointing)
            except (NotImplementedError, ValueError, TypeError, copy.Error) as error:
                self._disable(error)

    def _disable(self, error: Exception) -> None:
        self.reason = str(error)
        logger.warning(
            "Sequence-aware FLOP accounting unavailable; MFU and HFU unavailable: %s",
            error,
        )

    def _disable_hardware(self, error: Exception) -> None:
        if self.hardware_reason is None:
            self.hardware_reason = str(error)
            logger.warning(
                "Hardware FLOP accounting unavailable; HFU unavailable: %s", error
            )

    def _count_components(self, batch: BatchT) -> FlopCount:
        reference_precision = replace(
            self.precision,
            dtype=DEFAULT_PRECISION.dtype,
            fp8=False,
            autocast=False,
            weight_grad_dtype=None,
        )
        if self._model_only_precision:
            model = self.config.flops_per_batch(batch, precision=reference_precision)
        else:
            try:
                model = self.config.flops_per_batch(batch, precision=self.precision)
            except (NotImplementedError, ValueError, TypeError) as error:
                model = self.config.flops_per_batch(
                    batch, precision=reference_precision
                )
                self._disable_hardware(error)
                self._model_only_precision = True
        replay = FlopCount()
        if self.hardware_reason is None:
            try:
                replay = self.config.recompute_flops_per_batch(
                    batch, self.activation_checkpointing, precision=self.precision
                )
            except (NotImplementedError, ValueError, TypeError) as error:
                self._disable_hardware(error)
        result = model + FlopCount(
            recompute=None if self.hardware_reason is not None else replay.by_precision,
        )
        if self._model_only_precision:
            result = replace(result, forward=None, backward=None)
        return result

    def count_components(self, batches: Sequence[BatchT]) -> FlopCount | None:
        """Count model MFU and execution/replay HFU for all accumulation microbatches."""
        if self.reason is not None:
            return None
        try:
            total = FlopCount(
                recompute=None if self.hardware_reason is not None else PrecisionFlops()
            )
            for batch in batches:
                total += self._count_components(batch)
            return total
        except (NotImplementedError, ValueError, TypeError) as error:
            self._disable(error)
            return None
