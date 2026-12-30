import contextlib
import logging
from collections.abc import Generator
from typing import Literal

import attrs
import torch

from ydt_core.dtype import TORCH_DTYPE_MAP
from ydt_core.logging import log_once


@attrs.define(slots=False)
class AutomaticMixedPrecisionConfig:
    dtype: Literal["float16", "float32", "bfloat16"]
    """
    torch dtype to use for parameters when applying mixed precision via fully_shard or torch.autocast.
    This feature takes effect via fully_shard when data_parallel_shard_degree > 1 or
    context_parallel_degree > 1; it takes effect via torch.autocast when data_replicate_degree >= 1
    and no other parallelism is enabled, i.e. under DDP or single-device training.
    """

    @contextlib.contextmanager
    def context(self, device_type: str) -> Generator[None, None, None]:
        log_once(logging.INFO, "Mixed precision training is handled by AMP.")
        with torch.autocast(device_type, dtype=TORCH_DTYPE_MAP[self.dtype]):
            yield
