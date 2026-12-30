from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from torch.distributed._functional_collectives import (
    all_gather_tensor_autograd,
    wait_tensor,
)
from ydt_core.nn.models.mtp import ModelWithMTPBase, MTPPred

from ydt_rl.batch import (
    PolicyBatch,
    partition_policy_batch,
)
from ydt_rl.batch.builders.base import shard_batch
from ydt_rl.contracts import EntropyMode, PolicyOutput
from ydt_rl.policy.logprobs.fused import LogProbs, MTPLogProbs

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch.distributed.device_mesh import DeviceMesh
    from ydt_core.data.batch import LMBatchBase
    from ydt_core.data.sample import LMSample

    from ydt_rl.batch.builders import LMBatchBuilder
    from ydt_rl.config import MicrobatchConfig


def _forward_logprobs(
    model: Callable[..., torch.Tensor | MTPPred],
    batch: LMBatchBase[LMSample],
    logprobs: LogProbs,
    *,
    compute_mtp_loss: bool,
    cp_mesh: DeviceMesh | None,
) -> MTPPred:
    if not compute_mtp_loss and not isinstance(model, ModelWithMTPBase):
        values = model(batch=batch, output_function=logprobs)
        if not isinstance(values, torch.Tensor):
            raise TypeError(f"Expected a tensor from the language model, got {type(values)!r}")
        return MTPPred(values, None)

    mtp_logprobs = None
    if compute_mtp_loss:
        group = cp_mesh.get_group() if cp_mesh is not None and cp_mesh.size() > 1 else None
        mtp_logprobs = MTPLogProbs(LogProbs(impl=logprobs.impl), group)

    pred = model(
        batch=batch,
        output_function=logprobs,
        mtp_output_function=mtp_logprobs,
        compute_mtp=compute_mtp_loss,
    )
    if not isinstance(pred, MTPPred):
        raise TypeError(f"Expected MTPPred from the MTP model, got {type(pred)!r}")
    if compute_mtp_loss != (pred.mtp_output is not None):
        raise ValueError("MTP output does not match compute_mtp")
    return pred


def _gather_cp_values(
    values: torch.Tensor,
    *,
    cp_mesh: DeviceMesh | None,
    padding_size: int,
) -> torch.Tensor:
    if cp_mesh is None:
        return values

    gathered = cast(
        "torch.Tensor",
        wait_tensor(  # type: ignore[no-untyped-call]
            all_gather_tensor_autograd(
                values,
                gather_dim=0,
                group=cp_mesh.get_group(),
            )
        ),
    )
    if padding_size:
        gathered = gathered[:-padding_size]
    return gathered


def forward_microbatch(
    model: Callable[..., torch.Tensor | MTPPred],
    batch: PolicyBatch,
    *,
    logprobs: LogProbs,
    lm_batch_builder: LMBatchBuilder,
    expert_parallel_group: torch.distributed.ProcessGroup | None = None,
    cp_mesh: DeviceMesh | None = None,
    compute_mtp_loss: bool = False,
) -> PolicyOutput:
    model_batch = shard_batch(
        lm_batch_builder.build(batch),
        cp_mesh.size() if cp_mesh is not None else 1,
        cp_mesh.get_local_rank() if cp_mesh is not None else 0,
        expert_parallel_group,
    )
    pred = _forward_logprobs(model, model_batch, logprobs, compute_mtp_loss=compute_mtp_loss, cp_mesh=cp_mesh)

    def token_values(values: torch.Tensor) -> torch.Tensor:
        gathered = _gather_cp_values(values, cp_mesh=cp_mesh, padding_size=model_batch.padding_size)
        return gathered[: batch.input_ids.numel()]

    mtp_token_loss = token_values(-pred.mtp_output) if pred.mtp_output is not None else None
    entropy = pred.base_output[1] if logprobs.entropy != EntropyMode.NONE else None
    if entropy is not None and logprobs.entropy == EntropyMode.METRIC:
        entropy = entropy.detach()
    return PolicyOutput(
        log_probs=token_values(pred.base_output[0]),
        entropy=token_values(entropy) if entropy is not None else None,
        mtp_token_loss=mtp_token_loss,
    )


def compute_policy_log_probs(
    model: Callable[..., torch.Tensor | MTPPred],
    batch: PolicyBatch,
    *,
    logprobs: LogProbs,
    microbatch: MicrobatchConfig,
    lm_batch_builder: LMBatchBuilder,
    data_parallel_group: torch.distributed.ProcessGroup | None = None,
    expert_parallel_group: torch.distributed.ProcessGroup | None = None,
    cp_mesh: DeviceMesh | None = None,
) -> PolicyOutput:
    partition = partition_policy_batch(batch, microbatch, data_parallel_group=data_parallel_group)
    log_parts: list[torch.Tensor] = []
    entropy_parts: list[torch.Tensor] = []
    for policy_batch in partition.batches:
        output = forward_microbatch(
            model,
            policy_batch,
            logprobs=logprobs,
            lm_batch_builder=lm_batch_builder,
            expert_parallel_group=expert_parallel_group,
            cp_mesh=cp_mesh,
        )
        log_parts.append(output.log_probs)
        if logprobs.entropy != EntropyMode.NONE:
            assert output.entropy is not None
            entropy_parts.append(output.entropy)

    log_probs = partition.restore_order(torch.cat(log_parts, dim=0))
    entropy: torch.Tensor | None = None
    if logprobs.entropy != EntropyMode.NONE:
        entropy = partition.restore_order(torch.cat(entropy_parts, dim=0))
    return PolicyOutput(log_probs=log_probs, entropy=entropy)
