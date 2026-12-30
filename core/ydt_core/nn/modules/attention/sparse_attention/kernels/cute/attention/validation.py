from __future__ import annotations

import torch
from torch import Tensor

HEAD_DIMS = (32, 64, 128, 256)


def validate_qkv(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    indices: Tensor,
    *,
    cuda: bool = True,
) -> None:
    if query.ndim not in (3, 4) or key.ndim != query.ndim or value.shape != key.shape:
        raise ValueError(
            "Expected rank-three or rank-four Q/K/V with matching K/V shapes"
        )
    if any(t.device != query.device for t in (key, value, indices)):
        raise ValueError("Q/K/V and routes must be on the same device")
    if cuda and (
        query.device.type != "cuda"
        or any(t.dtype != torch.bfloat16 for t in (query, key, value))
    ):
        raise ValueError("CuTe attention requires CUDA BF16 Q/K/V")
    if cuda and query.device.index != torch.cuda.current_device():
        raise ValueError("Inputs must be on the current CUDA device")
    if not cuda and (
        not query.is_floating_point()
        or any(t.dtype != query.dtype for t in (key, value))
    ):
        raise ValueError("The reference requires matching floating Q/K/V dtypes")
    if query.shape[:-3] != key.shape[:-3] or not all(query.shape) or not all(key.shape):
        raise ValueError("Expected matching batch sizes and nonempty Q/K/V dimensions")
    if (
        query.shape[-2] % key.shape[-2]
        or query.shape[-1] != key.shape[-1]
        or query.shape[-1] not in HEAD_DIMS
    ):
        raise ValueError("Expected divisible GQA heads and head_dim 32, 64, 128 or 256")
