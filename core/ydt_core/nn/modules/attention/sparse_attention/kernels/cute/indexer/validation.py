import torch
from torch import Tensor

HEADS = (1, 2, 4, 8, 16, 32, 64)
HEAD_DIMS = (64, 128, 256)
TOPK_THREADS_PER_CTA = 256


def validate(q: Tensor, k: Tensor, head_weights: Tensor | None) -> None:
    if q.shape[1] not in HEADS or q.shape[2] not in HEAD_DIMS:
        raise NotImplementedError(
            "Supported geometry: H in (1,2,4,8,16,32,64), D in (64,128,256)"
        )
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype:
        raise ValueError("Expected BF16 Q and K")
    if head_weights is not None and head_weights.dtype != q.dtype:
        raise ValueError("Expected BF16 head weights")
    if not q.is_cuda or q.device.index != torch.cuda.current_device():
        raise ValueError("CuTe indexer requires the current CUDA device")
    if torch.cuda.get_device_capability(q.device)[0] not in (9, 10):
        raise NotImplementedError("The CuTe indexer requires SM9x or SM10x")
