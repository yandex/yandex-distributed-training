import abc
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import torch
from torch import nn

from ydt_core.data.batch import Batch
from ydt_core.experimental.distributed.pipeline_parallel.common import LM_HEAD_TAG
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_module_factory,
)
from ydt_core.nn import flops
from ydt_core.nn.initialization import WeightInitConfig, initialize_linear_normal


@torch.compile()
def softcap_logits(logits: torch.Tensor, softcap: float | None) -> torch.Tensor:
    """Compute softcapping in FP32 for reduced-precision inputs, preserving dtype."""
    if softcap is None:
        return logits
    dtype = logits.dtype
    if dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    return (softcap * torch.tanh(logits / softcap)).to(dtype)


def project_logits(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    logit_softcap: float | None,
) -> torch.Tensor:
    return softcap_logits(
        torch.nn.functional.linear(hidden, weight, bias), logit_softcap
    )


@runtime_checkable
class OutputFunction[BatchT: Batch](Protocol):
    def __call__(
        self,
        hidden: torch.Tensor,
        /,
        *,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        logit_softcap: float | None,
        batch: BatchT,
    ) -> torch.Tensor: ...


class ModuleWithOutputFunctionSupport[BatchT: Batch](abc.ABC):
    @abc.abstractmethod
    def forward(
        self,
        /,
        *,
        batch: BatchT,
        output_function: OutputFunction[BatchT],
        loss_scale_factor: float | torch.Tensor | None = None,
    ) -> torch.Tensor: ...


def flops_per_batch(
    sequence_lengths: Sequence[int],
    hidden_dim: int,
    vocab_size: int,
    *,
    weight_grad: bool = True,
    precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
) -> flops.FlopCount:
    """Count the vocabulary projection; MTP's detached shared weight skips dW."""
    return flops.linear(
        sum(sequence_lengths),
        hidden_dim,
        vocab_size,
        weight_grad=weight_grad,
        precision=precision,
    )


def recompute_flops_per_batch(
    sequence_lengths: Sequence[int],
    hidden_dim: int,
    vocab_size: int,
    *,
    precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
) -> flops.FlopCount:
    """Liger's unreduced loss replays logits even without activation checkpointing."""
    return flops.FlopCount(
        recompute=flops.PrecisionFlops.at_dtype(
            flops.gemm(sum(sequence_lengths), vocab_size, hidden_dim), precision.dtype
        )
    )


@pp_module_factory("GPU", op_name=LM_HEAD_TAG)
class OutputHead(nn.Linear):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        *,
        initialization: WeightInitConfig | None = None,
        logit_softcap: float | None = None,
    ) -> None:
        self.logit_softcap = logit_softcap
        self.initialization = initialization or WeightInitConfig()
        super().__init__(
            in_features,
            out_features,
            bias=bias,
            device=device,
            dtype=dtype,
        )

    @torch.no_grad()
    def reset_parameters(self) -> None:
        initialize_linear_normal(
            self,
            std=self.initialization.input_std,
        )

    def forward[BatchT: Batch](
        self,
        hidden: torch.Tensor,
        *,
        output_function: OutputFunction[BatchT] | None = None,
        batch: BatchT | None = None,
        detach_parameters: bool = False,
    ) -> torch.Tensor:
        # Detach after FSDP gathers the shared head, keeping gradients for hidden.
        weight: torch.Tensor = self.weight
        bias: torch.Tensor | None = self.bias
        if detach_parameters:
            weight = weight.detach()
            bias = bias.detach() if bias is not None else None

        if output_function is None:
            return project_logits(hidden, weight, bias, self.logit_softcap)
        if batch is None:
            raise ValueError("Output function requires batch")
        return output_function(
            hidden,
            weight=weight,
            bias=bias,
            logit_softcap=self.logit_softcap,
            batch=batch,
        )
