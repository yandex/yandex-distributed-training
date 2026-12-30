from __future__ import annotations

import torch

from .pinned import replace_storage_with_pinned_

# Host copies of optimizer state, by (param group index, param index, state key).
OptimizerHostBuffers = dict[tuple[int, int, str], torch.Tensor]


@torch.no_grad()
def move_optimizer_state(
    optimizer: torch.optim.Optimizer,
    device: torch.device | int | str,
    host_buffers: OptimizerHostBuffers | None = None,
    *,
    pinned: bool = False,
) -> None:
    """Move every tensor nested directly in optimizer parameter state.

    With ``host_buffers``, offloads copy into those host tensors and keep them for the next
    offload: a fresh pageable allocation page-faults during the copy, which is ~10x slower than
    copying into already-touched memory when every rank on a node offloads at once.

    With ``pinned``, missing host tensors are created as views of one exact-size pinned arena
    before copying (no pageable copy exists alongside it), and copies in both directions are
    asynchronous (pinned ~50 GB/s vs ~10 GB/s pageable).
    """
    target = torch.device(device)
    asynchronous = False
    if pinned and host_buffers is not None and target.type == "cpu":
        _create_pinned_host_buffers(optimizer, host_buffers)
    for group_index, group in enumerate(optimizer.param_groups):
        for param_index, parameter in enumerate(group["params"]):
            state = optimizer.state.get(parameter)
            if state is None:
                continue
            for key, value in state.items():
                if not isinstance(value, torch.Tensor) or value.device == target:
                    continue
                if host_buffers is not None and target.type == "cpu" and value.device.type != "cpu":
                    state[key], non_blocking = _copy_to_host_buffer(
                        host_buffers, (group_index, param_index, key), value
                    )
                else:
                    non_blocking = _local(value).is_pinned()
                    state[key] = value.to(device, non_blocking=non_blocking)
                asynchronous |= non_blocking
    if asynchronous:
        # Host buffers are read (checkpoint) or rewritten only after the copies complete.
        torch.cuda.current_stream().synchronize()


def _create_pinned_host_buffers(optimizer: torch.optim.Optimizer, buffers: OptimizerHostBuffers) -> None:
    created = []
    for group_index, group in enumerate(optimizer.param_groups):
        for param_index, parameter in enumerate(group["params"]):
            for key, value in optimizer.state.get(parameter, {}).items():
                if not isinstance(value, torch.Tensor) or value.device.type == "cpu":
                    continue
                if _local(value).numel() == 0:
                    continue
                buffer = buffers.get((group_index, param_index, key))
                if buffer is not None and type(buffer) is type(value) and _local(buffer).is_pinned():
                    continue
                # Untouched pageable memory takes no RAM; its storage is replaced by the arena below.
                buffer = torch.empty_like(value, device="cpu")
                buffers[group_index, param_index, key] = buffer
                created.append(_local(buffer))
    replace_storage_with_pinned_(created)


def _local(value: torch.Tensor) -> torch.Tensor:
    # DTensor-like states (YaFSDP RaggedShardDTensor) hold their data in a local shard.
    return getattr(value, "_local_tensor", value)


def _copy_to_host_buffer(
    buffers: OptimizerHostBuffers,
    key: tuple[int, int, str],
    value: torch.Tensor,
) -> tuple[torch.Tensor, bool]:
    local = _local(value)
    buffer = buffers.get(key)
    if buffer is not None and type(buffer) is type(value):
        buffer_local = _local(buffer)
        if buffer_local.shape == local.shape and buffer_local.dtype == local.dtype:
            non_blocking = buffer_local.is_pinned()
            buffer_local.copy_(local, non_blocking=non_blocking)
            return buffer, non_blocking
    buffer = value.to("cpu")
    buffers[key] = buffer
    return buffer, False
