import torch.nn as nn
from torch import Tensor

from ydt_core.experimental.optim.optimizers2d.param import Optimizer2DParam


class Optimizer2dModule(nn.Module):
    def transform_2d(
        self, state_dict: dict[str, Tensor]
    ) -> dict[str, Optimizer2DParam]:
        raise NotImplementedError(
            f"{type(self).__name__} does not implement transform_2d"
        )

    def reverse_transform_2d(self, state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
        raise NotImplementedError(
            f"{type(self).__name__} does not implement reverse_transform_2d"
        )
