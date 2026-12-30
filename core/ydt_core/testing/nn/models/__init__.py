import torch

from ydt_core.nn.modules import ModuleBase
from ydt_core.nn.modules._base import ModuleConfigBase


def model_factory[ModuleT: ModuleBase](
    config: ModuleConfigBase[ModuleT],
    device_type: str,
    max_position_idx: int | None = None,
) -> ModuleT:
    with torch.device(device_type):
        model = config.build_module()
        if max_position_idx is not None:
            model.warm_up_buffers(max_position_idx=max_position_idx)
    return model


__all__ = ["model_factory"]
