import abc
import logging
from typing import TYPE_CHECKING, Literal

import attrs

from ydt_core.distributed.parallel_dims import ParallelDims

if TYPE_CHECKING:
    from ydt_core.distributed.fsdp import DPCPModule

logger = logging.getLogger(__name__)


@attrs.define(slots=False)
class MixedPrecisionPolicyConfigBase[MixedPrecisionPolicyT](abc.ABC):
    param_dtype: Literal["float16", "float32", "bfloat16"] | None = None
    reduce_dtype: Literal["float16", "float32", "bfloat16"] = "float32"
    cast_forward_inputs: bool = False

    @abc.abstractmethod
    def get_mp_policy(self) -> MixedPrecisionPolicyT: ...


@attrs.define(slots=False, kw_only=True)
class FSDPConfigBase[
    DPCPModuleT: "DPCPModule",
    MixedPrecisionPolicyT,
](abc.ABC):
    reshard_after_forward: bool = True
    mp_policy: MixedPrecisionPolicyConfigBase[MixedPrecisionPolicyT]
    yccl: bool = attrs.field(default=False)

    @yccl.validator
    def validate_yccl(self, attribute: "attrs.Attribute[bool]", value: bool) -> None:
        if value and self.mp_policy.reduce_dtype != "bfloat16":
            raise ValueError(
                "YCCL requires reduce dtype to be bfloat16"
                f", but got {self.mp_policy.reduce_dtype}."
            )

    @abc.abstractmethod
    def apply(
        self, model: DPCPModuleT, parallel_dims: ParallelDims, skip_init: bool = False
    ) -> None:
        assert parallel_dims.fsdp_enabled or parallel_dims.pp_enabled
        self.validate_mixed_precision(model)

    def validate_mixed_precision(self, model: DPCPModuleT) -> None:
        from ydt_core.nn.modules.residual.single_pass_mhc import (  # noqa: PLC0415
            FinalSinglePassMHCRead,
            SinglePassMHCRead,
        )

        if (
            self.mp_policy.param_dtype == "bfloat16"
            and self.mp_policy.cast_forward_inputs
            and any(
                isinstance(module, (SinglePassMHCRead, FinalSinglePassMHCRead))
                for module in model.modules()
            )
        ):
            raise ValueError(
                "SinglePassMHC requires mp_policy.cast_forward_inputs=False with "
                "bfloat16 parameters to preserve FP32 incoming coefficients, "
                "including the final residual reader."
            )
        if self.mp_policy.reduce_dtype in ("float16", "bfloat16"):
            logger.warning(
                f"FSDP Mixed Precision reduce_dtype is {self.mp_policy.reduce_dtype}, "
                "training might be unstable."
            )
        if self.mp_policy.param_dtype == "float32":
            logger.warning(
                "FSDP Mixed Precision param_dtype is float32, training might be slow."
            )

    def init(self, model: DPCPModuleT, parallel_dims: ParallelDims) -> None:
        return None
