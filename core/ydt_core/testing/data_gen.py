import math
from enum import StrEnum, auto

import torch

from ydt_core.fp8.tensor import WEIGHT_QUANT_SIZE


class DataDistribution(StrEnum):
    RANDN = auto()
    OUTLIER = auto()
    ONES = auto()
    ZEROS = auto()
    BIMODAL = auto()
    HEAVY_TAIL = auto()
    LINSPACE = auto()
    MIXED_RANDN = auto()
    VERY_SMALL = auto()
    RAND = auto()
    BLOCKWISE_NON_UNIFORM = auto()


def _blockwise_non_uniform(shape: tuple[int, ...], device: str) -> torch.Tensor:
    """Generate a tensor whose quantization blocks have wildly different magnitudes.

    Each block gets an amplitude that is a power of two, with the exact block
    maximum pinned to the top-left element of the block. Any leading dimensions
    are treated as a flattened batch — (M, K) is just (1, M, K) internally.
    Useful for stressing blockwise fp8 quantization.
    """
    block_m, block_k = WEIGHT_QUANT_SIZE
    m, k = shape[-2:]

    assert m % block_m == 0, f"M={m} must be divisible by {block_m}"
    assert k % block_k == 0, f"K={k} must be divisible by {block_k}"

    num_m_blocks = m // block_m
    num_k_blocks = k // block_k
    num_batches = math.prod(shape[:-2])

    # Powers of two so different blocks exercise different float32 exponent bits.
    # Keep the exponent range modest to avoid overflow when converting to bfloat16.
    block_ids = torch.arange(
        num_batches * num_m_blocks * num_k_blocks,
        device=device,
        dtype=torch.float32,
    ).reshape(num_batches, num_m_blocks, num_k_blocks)
    block_amplitudes = 2.0 ** ((block_ids % 30) - 10.0)

    # Expand each block amplitude to a (block_m x block_k) tile covering the full tensor.
    amplitudes = block_amplitudes.repeat_interleave(block_m, dim=-2).repeat_interleave(
        block_k, dim=-1
    )

    weights = (
        torch.randn((num_batches, m, k), dtype=torch.float32, device=device)
        * amplitudes
        * 0.01
    )

    # Put the exact block maximum at the top-left element of every block.
    block_rows = torch.arange(num_m_blocks, device=device) * block_m
    block_cols = torch.arange(num_k_blocks, device=device) * block_k
    row_idx, col_idx = torch.meshgrid(block_rows, block_cols, indexing="ij")
    weights[:, row_idx, col_idx] = block_amplitudes

    return weights.reshape(shape).to(torch.bfloat16)


def _get_distribution(  # noqa: PLR0911
    shape: tuple[int, ...], device: str, mode: DataDistribution = DataDistribution.RANDN
) -> torch.Tensor:
    match mode:
        case DataDistribution.RANDN:
            return torch.randn(shape, dtype=torch.bfloat16, device=device)

        case DataDistribution.OUTLIER:
            x = torch.randn(shape, dtype=torch.bfloat16, device=device) * 10.0
            x = x.view(-1)
            x[0] = 10_000.0
            return x.view(shape)

        case DataDistribution.ONES:
            return torch.ones(shape, dtype=torch.bfloat16, device=device)

        case DataDistribution.ZEROS:
            return torch.zeros(shape, dtype=torch.bfloat16, device=device)

        case DataDistribution.BIMODAL:
            return torch.nn.functional.relu(
                torch.randn(shape, dtype=torch.bfloat16, device=device) * 100.0
            )

        case DataDistribution.HEAVY_TAIL:
            return torch.randn(shape, dtype=torch.bfloat16, device=device) ** 3

        case DataDistribution.LINSPACE:
            return torch.linspace(
                -1, 1, shape[-1], dtype=torch.bfloat16, device=device
            ).expand(shape)

        case DataDistribution.MIXED_RANDN:
            lhalf = shape[-1] // 2
            rhalf = shape[-1] - lhalf
            left = (
                torch.randn((*shape[:-1], lhalf), dtype=torch.bfloat16, device=device)
                * 0.01
            )
            right = (
                torch.randn((*shape[:-1], rhalf), dtype=torch.bfloat16, device=device)
                * 100.0
            )
            return torch.cat([left, right], dim=-1)

        case DataDistribution.VERY_SMALL:
            return torch.randn(shape, dtype=torch.bfloat16, device=device) * 1e-4

        case DataDistribution.RAND:
            return torch.rand(shape, dtype=torch.bfloat16, device=device)

        case DataDistribution.BLOCKWISE_NON_UNIFORM:
            return _blockwise_non_uniform(shape, device)

        case _:
            raise NotImplementedError(f"Unsupported data distribution: {mode}")


def generate_data(
    shape: tuple[int, ...], device: str, mode: DataDistribution = DataDistribution.RANDN
) -> torch.Tensor:
    return _get_distribution(shape, device, mode).contiguous()
