import attrs
import torch.nn as nn


@attrs.define(slots=False)
class Float8Config:
    quant_all_gather: bool = True


class Float8Module(nn.Module):
    def apply_float8(self, config: Float8Config) -> None:
        from ydt_core.distributed.activation_checkpointing import (  # noqa: PLC0415
            unwrap_module,
        )

        for child in self.children():
            if isinstance(child := unwrap_module(child), Float8Module):
                child.apply_float8(config)


__all__: list[str] = ["Float8Config", "Float8Module"]
