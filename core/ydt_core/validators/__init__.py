# adopted from https://github.com/pytorch/torchtitan/blob/main/torchtitan/components/validate.py
# flake8: noqa: F722
import abc
from dataclasses import replace
from typing import Any

import attrs
import torch
import tyro
from beartype import beartype
from jaxtyping import Float, Int

from ydt_core.compile import CompileConfig
from ydt_core.data.batch import Batch, BatchIterableConfigBase
from ydt_core.device import device_type
from ydt_core.distributed.parallel_dims import ParallelDims
from ydt_core.jaxtyping import jaxtyped
from ydt_core.logging.metrics import MetricsProcessor
from ydt_core.logging.metrics.metric import Metric, ReduceOp
from ydt_core.model import TrainModelBase

from ._base import ValidatorBase, ValidatorConfigBase


@attrs.define(slots=False)
class ValidatorConfig[BatchT: Batch](ValidatorConfigBase[BatchT], abc.ABC):
    dataloader: BatchIterableConfigBase[BatchT] = attrs.field(kw_only=True)
    num_steps: int = tyro.MISSING
    """How many validation steps to run."""
    fixed: bool = False
    """If True, dataloader will be reset after each validation."""

    def build_validator[CompileConfigT: CompileConfig](
        self,
        model: TrainModelBase[BatchT, CompileConfigT],
        gradient_accumulation_steps: int = 1,
        parallel_dims: ParallelDims | None = None,
        metrics_processor: MetricsProcessor | None = None,
    ) -> "Validator[BatchT]":
        return Validator(
            config=self,
            model=model,
            gradient_accumulation_steps=gradient_accumulation_steps,
            parallel_dims=parallel_dims,
            metrics_processor=metrics_processor,
        )


class Validator[BatchT: Batch](ValidatorBase[BatchT]):
    """Simple validator focused on correctness and integration."""

    config: ValidatorConfig[BatchT]

    def __init__[CompileConfigT: CompileConfig](
        self,
        config: ValidatorConfig[BatchT],
        model: TrainModelBase[BatchT, CompileConfigT],
        gradient_accumulation_steps: int = 1,
        parallel_dims: ParallelDims | None = None,
        metrics_processor: MetricsProcessor | None = None,
    ):
        super().__init__(config)
        self.model = model
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.parallel_dims = parallel_dims
        self.metrics_processor = metrics_processor

        self.dataloader = config.dataloader.build_iterable(
            parallel_dims=self.parallel_dims
        )
        self.data_iterator = iter(self.dataloader)

    @torch.no_grad()
    @jaxtyped(typechecker=beartype)
    def forward_step(
        self,
        batch: BatchT,
        global_total_batch_masked_size: Int[torch.Tensor, ""],
        global_total_batch_size: Int[torch.Tensor, ""],
    ) -> Float[torch.Tensor, ""]:
        masked_loss_scale_factor = 1 / global_total_batch_masked_size.clamp_min(1)
        loss_scale_factor = 1 / global_total_batch_size
        loss = self.model(
            batch=batch,
            masked_loss_scale_factor=masked_loss_scale_factor,
            loss_scale_factor=loss_scale_factor,
        )
        return loss

    def validation_step(self) -> torch.Tensor:
        batches = [
            next(self.data_iterator).to(device_type, non_blocking=True)
            for _ in range(self.gradient_accumulation_steps)
        ]
        global_total_batch_masked_size = torch.tensor(
            sum(batch.masked_target_size for batch in batches), device=device_type
        )
        global_total_batch_size = torch.tensor(
            sum(batch.size for batch in batches), device=device_type
        )
        if self.parallel_dims is not None and self.parallel_dims.dp_enabled:
            torch.distributed.all_reduce(
                global_total_batch_masked_size,
                op=torch.distributed.ReduceOp.SUM,
                group=self.parallel_dims.meshes["dp"].get_group(),
            )
            torch.distributed.all_reduce(
                global_total_batch_size,
                op=torch.distributed.ReduceOp.SUM,
                group=self.parallel_dims.meshes["dp"].get_group(),
            )

        losses = []
        for batch in batches:
            loss = self.forward_step(
                batch,
                global_total_batch_masked_size=global_total_batch_masked_size,
                global_total_batch_size=global_total_batch_size,
            )
            losses.append(loss)
        loss = torch.sum(torch.stack(losses))
        return loss

    def validate(self, step: int) -> None:
        """Runs validation at the given training step.

        Args:
            step: Global training step number.
        """
        losses = []
        for val_step in range(self.config.num_steps):
            with self.model.enable_activation_stats(
                val_step % self.config.model_metrics_freq == 0
            ):
                loss = self.validation_step()
            losses.append(loss)
        loss = torch.mean(torch.stack(losses))
        activation_stats_metrics = self.model.get_activation_stat_metrics()
        self.model.reset_activation_stats()
        if self.metrics_processor is not None:
            self.metrics_processor.log(
                metrics=[
                    Metric(
                        f"validation/{self.config.name}/loss",
                        loss.to("cpu", non_blocking=True),
                        reduce_op=ReduceOp.SUM,
                    ),
                    *(
                        replace(
                            metric,
                            name=f"validation/{self.config.name}/activations/{metric.name}",
                        )
                        for metric in activation_stats_metrics
                    ),
                ],
                step=step,
            )
        if self.config.fixed:
            self.data_iterator.reset()

    def state_dict(self) -> dict[str, Any]:
        return {"dataloader": self.dataloader.state_dict()}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.dataloader.load_state_dict(state_dict["dataloader"])

    def close(self) -> None:
        self.dataloader.close()


__all__ = [
    "Validator",
    "ValidatorBase",
    "ValidatorConfig",
    "ValidatorConfigBase",
]
