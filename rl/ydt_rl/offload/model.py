from __future__ import annotations

import torch
from torch.distributed.fsdp import FSDPModule
from ya_fsdp import YaFSDPModule


@torch.no_grad()
def reshard_fsdp_model(model: torch.nn.Module) -> None:
    for module in reversed(tuple(model.modules())):
        if isinstance(module, (FSDPModule, YaFSDPModule)):
            module.reshard()


@torch.no_grad()
def move_model(model: torch.nn.Module, device: torch.device | int | str) -> None:
    if isinstance(model, YaFSDPModule):
        target = torch.device(device) if not isinstance(device, int) else None
        if target is not None and target.type == "cpu":
            model.suspend()
        else:
            model.resume()
        return
    reshard_fsdp_model(model)
    model.to(device)
