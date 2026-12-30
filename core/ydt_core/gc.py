# adopted from https://github.com/pytorch/torchtitan/blob/main/torchtitan/tools/utils.py
import gc
import importlib
import logging
import time

import attrs
import torch
from torch.utils.viz._cycles import warn_tensor_cycles

logger = logging.getLogger(__name__)


@attrs.define(slots=False)
class GarbageCollectorConfig:
    freq: int = attrs.field(default=100, validator=attrs.validators.gt(0))
    """Python garbage control scheduling interval, in steps."""
    debug: bool = False
    """
    Whether to enable GC debugging mode. This will perform gc.collect() at every step to
    detect if there is a reference cycle that includes a CUDA Tensor.
    Note that you may want to lower the training steps to avoid generating too
    many temporary files.
    """

    def build_gc(self) -> "GarbageCollector":
        return GarbageCollector(self)


# used to avoid stragglers in garbage collection
class GarbageCollector:
    def __init__(self, config: GarbageCollectorConfig):
        self.config = config
        # Import Dynamo and collect its torch.fx.wrap() frame cycles before the first
        # checkpointed forward. Remove after https://github.com/pytorch/pytorch/issues/195586.
        importlib.import_module("torch._dynamo")
        gc.disable()
        self.collect("Initial GC collection", generation=2)
        if config.debug:
            if (
                not torch.distributed.is_initialized()
                or torch.distributed.get_rank() == 0
            ):
                warn_tensor_cycles()  # type: ignore[no-untyped-call]

    def run(self, step_count: int) -> None:
        if self.config.debug:
            self.collect(
                "Force GC to perform collection to obtain debug information",
                generation=2,
            )
            gc.collect()
        elif step_count > 1 and step_count % self.config.freq == 0:
            self.collect("Performing periodical GC collection")

    @staticmethod
    def collect(reason: str, generation: int = 1) -> None:
        begin = time.monotonic()
        gc.collect(generation)
        logger.info(f"[GC] {reason} {time.monotonic() - begin:.2f} seconds.")
