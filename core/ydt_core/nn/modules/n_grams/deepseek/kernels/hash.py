"""TileLang hashing with fused compressed-token window preparation."""
# ruff: noqa: PLC0415

import torch


@torch.library.custom_op("ydt::engram_hash_tokens", mutates_args=())
def hash_tokens(
    combined: torch.Tensor,
    destinations: torch.Tensor,
    multipliers: torch.Tensor,
    sizes: torch.Tensor,
    offsets: torch.Tensor,
    pad_id: int,
) -> torch.Tensor:
    from .engram_hash_cuda import get_engram_hash_kernel_cuda

    output = torch.empty(
        (destinations.shape[0], sizes.numel()),
        device=combined.device,
        dtype=torch.int32,
    )
    if destinations.shape[0]:
        with torch.cuda.device(combined.device):
            kernel = get_engram_hash_kernel_cuda(
                multipliers.shape[0], sizes.shape[-1], pad_id
            )
            kernel(
                combined,
                destinations,
                multipliers,
                sizes,
                offsets,
                output,
            )
    return output


@hash_tokens.register_fake
def _hash_tokens_fake(
    combined: torch.Tensor,
    destinations: torch.Tensor,
    multipliers: torch.Tensor,
    sizes: torch.Tensor,
    offsets: torch.Tensor,
    pad_id: int,
) -> torch.Tensor:
    return torch.empty(
        (destinations.shape[0], sizes.numel()),
        device=combined.device,
        dtype=torch.int32,
    )
