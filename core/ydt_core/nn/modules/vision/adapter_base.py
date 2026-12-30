from abc import abstractmethod
from collections.abc import Sequence
from itertools import pairwise

from ydt_core.distributed.activation_checkpointing import ActivationCheckpointingConfig
from ydt_core.nn import flops
from ydt_core.nn.modules import ModuleConfigBase


class VisionAdapterConfigBase[ModuleT](ModuleConfigBase[ModuleT, int]):
    spatial_merge_size: int

    @property
    @abstractmethod
    def projection_dims(self) -> tuple[int, ...]: ...

    def _projection_flops(
        self,
        num_patches: int,
        dims: Sequence[int],
        precision: flops.FlopPrecision,
    ) -> flops.FlopCount:
        rows, remainder = divmod(num_patches, self.spatial_merge_size**2)
        if remainder:
            raise ValueError("Adapter patch count must be divisible by merge area")
        return sum(
            (
                flops.linear(rows, src, dst, precision=precision)
                for src, dst in pairwise(dims)
            ),
            flops.FlopCount(),
        )

    def flops_per_batch(
        self,
        num_patches: int,
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        return self._projection_flops(num_patches, self.projection_dims, precision)

    def recompute_flops_per_batch(
        self,
        num_patches: int,
        config: ActivationCheckpointingConfig | None = None,
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        if config is None:
            return flops.FlopCount()
        # Non-reentrant checkpointing stops when the final linear's inputs are saved.
        return self._projection_flops(
            num_patches, self.projection_dims[:-1], precision
        ).forward_count()
