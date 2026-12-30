from typing import Any

from .meta_object_manager import PPMetaObjectsInfo
from .stage_controller import StageController as StageController


def meta_run(
    config: Any,
    pp_config: Any,
    device: Any,
    *,
    profiling_config: Any = None,
    tensor_operations: Any = None,
) -> PPMetaObjectsInfo:
    """Compatibility entrypoint; YDT preparation lives in the host integration."""
    from ydt_core.experimental.distributed.pp_meta_run import (  # noqa: PLC0415
        meta_run as run_ydt_meta,
    )

    return run_ydt_meta(
        config,
        pp_config,
        device,
        profiling_config=profiling_config,
        tensor_operations=tensor_operations,
    )
