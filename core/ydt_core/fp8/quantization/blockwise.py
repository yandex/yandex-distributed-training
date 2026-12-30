# ruff: noqa: N803, PLR2004, N806

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

_MAX_E4M3_VAL = torch.finfo(torch.float8_e4m3fn).max
_MAX_FP32_VAL = torch.finfo(torch.float32).max


_BLOCK_CONFIGS = [
    triton.Config(
        {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128}, num_warps=4, num_stages=1
    ),
    triton.Config(
        {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128}, num_warps=8, num_stages=1
    ),
    triton.Config(
        {"BLOCK_SIZE_M": 1024, "BLOCK_SIZE_N": 128}, num_warps=8, num_stages=1
    ),
    triton.Config(
        {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 1024}, num_warps=8, num_stages=1
    ),
]


def _prune_block_configs(configs, _, **kwargs):  # type: ignore[no-untyped-def]
    qbm = kwargs["QUANT_BLOCK_SIZE_M"]
    qbn = kwargs["QUANT_BLOCK_SIZE_N"]

    return [
        cfg
        for cfg in configs
        if cfg.kwargs["BLOCK_SIZE_M"] % qbm == 0
        and cfg.kwargs["BLOCK_SIZE_N"] % qbn == 0
    ]


@triton.autotune(  # type: ignore[misc]
    configs=_BLOCK_CONFIGS,
    key=["QUANT_BLOCK_SIZE_M", "QUANT_BLOCK_SIZE_N"],
    prune_configs_by={"early_config_prune": _prune_block_configs},
)
@triton.jit  # type: ignore[misc]
def _quant_kernel(  # type: ignore[no-untyped-def]
    src_ptr,
    dst_ptr,
    scale_ptr,
    M: int,
    N: int,
    HAS_BATCH_DIM: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    QUANT_BLOCK_SIZE_M: tl.constexpr,
    QUANT_BLOCK_SIZE_N: tl.constexpr,
    _MAX_E4M3_VAL: tl.constexpr,
    _MAX_FP32_VAL: tl.constexpr,
) -> None:
    tl.static_assert(BLOCK_SIZE_M % QUANT_BLOCK_SIZE_M == 0)
    tl.static_assert(BLOCK_SIZE_N % QUANT_BLOCK_SIZE_N == 0)

    SCALE_BLOCK_M: tl.constexpr = BLOCK_SIZE_M // QUANT_BLOCK_SIZE_M
    SCALE_BLOCK_N: tl.constexpr = BLOCK_SIZE_N // QUANT_BLOCK_SIZE_N

    pid_b = tl.program_id(axis=0) * HAS_BATCH_DIM
    pid_m = tl.program_id(axis=1)
    pid_n = tl.program_id(axis=2)

    scale_N = tl.cdiv(N, QUANT_BLOCK_SIZE_N)
    scale_M = tl.cdiv(M, QUANT_BLOCK_SIZE_M)

    batch_off = pid_b.to(tl.int64) * M * N
    src_ptr += batch_off
    dst_ptr += batch_off

    scale_ptr += pid_b.to(tl.int64) * scale_M * scale_N

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    # instead of using this:
    # offs = offs_m[:, None] * N + offs_n[None, :]
    # we use this hack to avoid int32 overflow
    row_off = pid_m.to(tl.int64) * BLOCK_SIZE_M * N
    src_ptr += row_off
    dst_ptr += row_off
    offs = tl.arange(0, BLOCK_SIZE_M)[:, None] * N + offs_n[None, :]

    src = tl.load(src_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    src_4d = tl.reshape(
        src, (SCALE_BLOCK_M, QUANT_BLOCK_SIZE_M, SCALE_BLOCK_N, QUANT_BLOCK_SIZE_N)
    )

    amax = tl.max(tl.abs(src_4d), axis=3)
    amax = tl.max(amax, axis=1)

    scale = compute_scale_from_amax(amax, _MAX_E4M3_VAL, _MAX_FP32_VAL)
    scale_inv = 1.0 / scale

    scale_4d = tl.reshape(scale, (SCALE_BLOCK_M, 1, SCALE_BLOCK_N, 1))
    dst = tl.reshape(src_4d * scale_4d, (BLOCK_SIZE_M, BLOCK_SIZE_N)).to(tl.float8e4nv)

    tl.store(dst_ptr + offs, dst, mask=mask)

    scale_offs_m = pid_m * SCALE_BLOCK_M + tl.arange(0, SCALE_BLOCK_M)
    scale_offs_n = pid_n * SCALE_BLOCK_N + tl.arange(0, SCALE_BLOCK_N)
    scale_mask = (scale_offs_m[:, None] < scale_M) & (scale_offs_n[None, :] < scale_N)

    scale_offs = scale_offs_m[:, None] * scale_N + scale_offs_n[None, :]
    tl.store(scale_ptr + scale_offs, scale_inv, mask=scale_mask)


@triton_op("ydt::quant", mutates_args=("dst", "scale"))
def _quant(
    src: torch.Tensor,
    quant_block_size_m: int,
    quant_block_size_n: int,
    dst: torch.Tensor,
    scale: torch.Tensor,
) -> None:
    assert src.device.type == "cuda"
    assert dst.device.type == "cuda"
    assert scale.device.type == "cuda"

    assert dst.dtype == torch.float8_e4m3fn, (
        f"Only float8_e4m3fn is supported, got {dst.dtype}"
    )

    assert src.is_contiguous()
    assert src.dim() >= 2, f"src must have at least 2 dimensions, got {src.dim()}"

    M, N = src.shape[-2], src.shape[-1]

    expected_scale_m = int(triton.cdiv(M, quant_block_size_m))
    expected_scale_n = int(triton.cdiv(N, quant_block_size_n))
    assert scale.shape[-2:] == (expected_scale_m, expected_scale_n), (
        f"Expected scale shape [..., {expected_scale_m}, {expected_scale_n}], "
        f"got [..., {scale.shape[-2]}, {scale.shape[-1]}]"
    )

    assert src.shape[:-2] == scale.shape[:-2], (
        f"Prefix shape mismatch: src {src.shape[:-2]} vs scale {scale.shape[:-2]}"
    )

    assert dst.is_contiguous()
    assert dst.shape == src.shape, f"dst shape {dst.shape} != src shape {src.shape}"
    assert scale.is_contiguous()
    assert scale.dtype == torch.float32

    canon_src = src.view(-1, M, N)
    canon_dst = dst.view(-1, M, N)
    canon_scale = scale.view(-1, expected_scale_m, expected_scale_n)

    B = canon_src.shape[0]

    grid = lambda meta: (  # noqa: E731
        B,
        triton.cdiv(M, meta["BLOCK_SIZE_M"]),
        triton.cdiv(N, meta["BLOCK_SIZE_N"]),
    )

    wrap_triton(_quant_kernel)[grid](
        canon_src,
        canon_dst,
        canon_scale,
        M=M,
        N=N,
        HAS_BATCH_DIM=B > 1,
        QUANT_BLOCK_SIZE_M=quant_block_size_m,
        QUANT_BLOCK_SIZE_N=quant_block_size_n,
        _MAX_E4M3_VAL=_MAX_E4M3_VAL,
        _MAX_FP32_VAL=_MAX_FP32_VAL,
    )


def quant(
    src: torch.Tensor,
    quant_block_size: tuple[int, int],
    dst: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Quantizes a tensor to FP8 using blockwise quantization.

    This function performs blockwise quantization of the input tensor to FP8 (E4M3 format by default).
    The quantization is performed in blocks of size :attr:`quant_block_size`, where each block
    shares a single scale factor computed from the maximum absolute value (amax) within that block.
    The scale is computed as a power-of-2 value to maximize precision.

    The input tensor must have at least 2 dimensions, where the last two dimensions are quantized.
    All leading dimensions are treated as batch dimensions and preserved in the output.

    Args:
        src (Tensor): The input tensor to quantize. Must have at least 2 dimensions and be
            contiguous. The last two dimensions ``[M, N]`` will be quantized.
        quant_block_size (tuple[int, int]): A tuple ``(quant_block_size_m, quant_block_size_n)``
            specifying the block size for quantization. Each block of this size will share a
            single scale factor. The scale tensor will have shape
            ``[..., ceil(M/quant_block_size_m), ceil(N/quant_block_size_n)]``.

    Keyword Args:
        dst (Tensor, optional): The output tensor to store quantized values. Must have the same
            shape as :attr:`src` and dtype :attr:`dtype`. If ``None``, a new tensor will be
            allocated. Default: ``None``.
        scale (Tensor, optional): The output tensor to store scale factors. Must have dtype
            ``torch.float32`` and shape ``[..., ceil(M/quant_block_size_m), ceil(N/quant_block_size_n)]``
            where ``M, N = src.shape[-2:]``. The prefix dimensions must match ``src.shape[:-2]``.
            If ``None``, a new tensor will be allocated. Default: ``None``.

    Returns:
        tuple[Tensor, Tensor]: A tuple containing:
            - **dst** (Tensor): The quantized tensor with dtype ``torch.float8_e4m3fn`` and same shape as :attr:`src`.
            - **scale** (Tensor): The scale factors tensor with dtype ``torch.float32`` and shape
              ``[..., ceil(M/quant_block_size_m), ceil(N/quant_block_size_n)]``.

    Example::

        >>> import torch
        >>> from ydt_core.fp8.quantization.blockwise import quant
        >>> src = torch.randn(4, 128, 256, dtype=torch.bfloat16)
        >>> quantized, scale = quant(src, quant_block_size=(128, 128))
        >>> print(quantized.shape)  # torch.Size([4, 128, 256])
        >>> print(quantized.dtype)  # torch.float8_e4m3fn
        >>> print(scale.shape)      # torch.Size([4, 1, 2])
        >>> print(scale.dtype)      # torch.float32
    """
    if dst is None:
        dst = torch.empty_like(src, dtype=torch.float8_e4m3fn)

    quant_block_size_m, quant_block_size_n = quant_block_size

    if scale is None:
        scale_shape = [
            *src.shape[:-2],
            int(triton.cdiv(src.shape[-2], quant_block_size_m)),
            int(triton.cdiv(src.shape[-1], quant_block_size_n)),
        ]
        scale = src.new_empty(scale_shape, dtype=torch.float32)

    _quant(
        src,
        quant_block_size_m=quant_block_size_m,
        quant_block_size_n=quant_block_size_n,
        dst=dst,
        scale=scale,
    )

    return dst, scale


@triton.autotune(  # type: ignore[misc]
    configs=_BLOCK_CONFIGS,
    key=["QUANT_BLOCK_SIZE_M", "QUANT_BLOCK_SIZE_N"],
    prune_configs_by={"early_config_prune": _prune_block_configs},
)
@triton.jit  # type: ignore[misc]
def _dequant_kernel(  # type: ignore[no-untyped-def]
    src_ptr,
    scale_ptr,
    dst_ptr,
    M: int,
    N: int,
    HAS_BATCH_DIM: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    QUANT_BLOCK_SIZE_M: tl.constexpr,
    QUANT_BLOCK_SIZE_N: tl.constexpr,
) -> None:
    tl.static_assert(BLOCK_SIZE_M % QUANT_BLOCK_SIZE_M == 0)
    tl.static_assert(BLOCK_SIZE_N % QUANT_BLOCK_SIZE_N == 0)

    SCALE_BLOCK_M: tl.constexpr = BLOCK_SIZE_M // QUANT_BLOCK_SIZE_M
    SCALE_BLOCK_N: tl.constexpr = BLOCK_SIZE_N // QUANT_BLOCK_SIZE_N

    pid_b = tl.program_id(axis=0) * HAS_BATCH_DIM
    pid_m = tl.program_id(axis=1)
    pid_n = tl.program_id(axis=2)

    scale_N = tl.cdiv(N, QUANT_BLOCK_SIZE_N)
    scale_M = tl.cdiv(M, QUANT_BLOCK_SIZE_M)

    batch_off = pid_b.to(tl.int64) * M * N
    src_ptr += batch_off
    dst_ptr += batch_off

    scale_batch_off = pid_b.to(tl.int64) * scale_M * scale_N
    scale_ptr += scale_batch_off

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    # instead of using this:
    # offs = offs_m[:, None] * N + offs_n[None, :]
    # we use this hack to avoid int32 overflow
    row_off = pid_m.to(tl.int64) * BLOCK_SIZE_M * N
    src_ptr += row_off
    dst_ptr += row_off
    offs = tl.arange(0, BLOCK_SIZE_M)[:, None] * N + offs_n[None, :]

    src = tl.load(src_ptr + offs, mask=mask).to(tl.float32)

    scale_offs_m = pid_m * SCALE_BLOCK_M + tl.arange(0, SCALE_BLOCK_M)
    scale_offs_n = pid_n * SCALE_BLOCK_N + tl.arange(0, SCALE_BLOCK_N)
    scale_mask = (scale_offs_m[:, None] < scale_M) & (scale_offs_n[None, :] < scale_N)
    scale_offs = scale_offs_m[:, None] * scale_N + scale_offs_n[None, :]
    scale = tl.load(scale_ptr + scale_offs, mask=scale_mask, other=0.0)

    src = tl.reshape(
        src, (SCALE_BLOCK_M, QUANT_BLOCK_SIZE_M, SCALE_BLOCK_N, QUANT_BLOCK_SIZE_N)
    )
    scale = tl.reshape(scale, (SCALE_BLOCK_M, 1, SCALE_BLOCK_N, 1))
    dst = tl.reshape(src * scale, (BLOCK_SIZE_M, BLOCK_SIZE_N)).to(
        dst_ptr.dtype.element_ty
    )

    tl.store(dst_ptr + offs, dst, mask=mask)


@triton_op("ydt::dequant", mutates_args=("dst",))
def _dequant(
    src: torch.Tensor,
    scale: torch.Tensor,
    quant_block_size_m: int,
    quant_block_size_n: int,
    dst: torch.Tensor,
) -> None:
    assert src.device.type == "cuda"
    assert scale.device.type == "cuda"
    assert dst.device.type == "cuda"

    assert src.is_contiguous()
    assert scale.is_contiguous()
    assert src.dtype == torch.float8_e4m3fn, f"Expected float8_e4m3fn, got {src.dtype}"
    assert scale.dtype == torch.float32
    assert src.dim() >= 2, f"src must have at least 2 dimensions, got {src.dim()}"

    M, N = src.shape[-2], src.shape[-1]

    expected_scale_m = int(triton.cdiv(M, quant_block_size_m))
    expected_scale_n = int(triton.cdiv(N, quant_block_size_n))
    assert scale.shape[-2:] == (expected_scale_m, expected_scale_n), (
        f"Expected scale shape [..., {expected_scale_m}, {expected_scale_n}], "
        f"got [..., {scale.shape[-2]}, {scale.shape[-1]}]"
    )

    assert src.shape[:-2] == scale.shape[:-2], (
        f"Prefix shape mismatch: src {src.shape[:-2]} vs scale {scale.shape[:-2]}"
    )

    assert dst.is_contiguous()
    assert dst.shape == src.shape, f"dst shape {dst.shape} != src shape {src.shape}"

    canon_src = src.view(-1, M, N)
    canon_scale = scale.view(-1, expected_scale_m, expected_scale_n)
    canon_dst = dst.view(-1, M, N)

    B = canon_src.shape[0]

    grid = lambda meta: (  # noqa: E731
        B,
        triton.cdiv(M, meta["BLOCK_SIZE_M"]),
        triton.cdiv(N, meta["BLOCK_SIZE_N"]),
    )

    wrap_triton(_dequant_kernel)[grid](
        canon_src,
        canon_scale,
        canon_dst,
        M=M,
        N=N,
        HAS_BATCH_DIM=B > 1,
        QUANT_BLOCK_SIZE_M=quant_block_size_m,
        QUANT_BLOCK_SIZE_N=quant_block_size_n,
    )


def dequant(
    src: torch.Tensor,
    scale: torch.Tensor,
    quant_block_size: tuple[int, int],
    dst: torch.Tensor | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    r"""Dequantizes an FP8 tensor back to a higher precision dtype using blockwise scales.

    This function performs blockwise dequantization of an FP8 quantized tensor back to a higher
    precision dtype (bfloat16 by default). The dequantization multiplies each quantized block
    by its corresponding scale factor from the :attr:`scale` tensor.

    The input tensor must have at least 2 dimensions, where the last two dimensions are dequantized.
    All leading dimensions are treated as batch dimensions and preserved in the output.

    Args:
        src (Tensor): The quantized input tensor. Must have dtype ``torch.float8_e4m3fn``, at least
            2 dimensions, and be contiguous. The last two dimensions ``[M, N]`` will be dequantized.
        scale (Tensor): The scale factors tensor used for dequantization. Must have dtype
            ``torch.float32`` and shape ``[..., ceil(M/quant_block_size_m), ceil(N/quant_block_size_n)]``
            where ``M, N = src.shape[-2:]``. The prefix dimensions must match ``src.shape[:-2]``.
            Must be contiguous.
        quant_block_size (tuple[int, int]): A tuple ``(quant_block_size_m, quant_block_size_n)``
            specifying the block size used during quantization. This must match the block size
            used when quantizing the tensor.

    Keyword Args:
        dst (Tensor, optional): The output tensor to store dequantized values. Must have the same
            shape as :attr:`src` and dtype :attr:`dtype`. If ``None``, a new tensor will be
            allocated. Default: ``None``.
        dtype (:class:`torch.dtype`, optional): The desired data type for the dequantized output.
            Default: ``torch.bfloat16``.

    Returns:
        Tensor: The dequantized tensor with dtype :attr:`dtype` and same shape as :attr:`src`.

    Example::

        >>> import torch
        >>> from ydt_core.fp8.quantization.blockwise import quant, dequant
        >>> src = torch.randn(4, 128, 256, dtype=torch.bfloat16)
        >>> quantized, scale = quant(src, quant_block_size=(128, 128))
        >>> dequantized = dequant(quantized, scale, quant_block_size=(128, 128))
        >>> print(dequantized.shape)  # torch.Size([4, 128, 256])
        >>> print(dequantized.dtype)  # torch.bfloat16
    """
    if dst is None:
        dst = torch.empty_like(src, dtype=dtype)

    quant_block_size_m, quant_block_size_n = quant_block_size

    _dequant(
        src,
        scale,
        quant_block_size_m=quant_block_size_m,
        quant_block_size_n=quant_block_size_n,
        dst=dst,
    )

    return dst


@triton.jit  # type: ignore[misc]
def compute_scale_from_amax(
    amax: tl.tensor,
    _MAX_E4M3_VAL: tl.constexpr,
    _MAX_FP32_VAL: tl.constexpr,
) -> tl.tensor:
    scale = tl.where(amax == 0, 1.0, _MAX_E4M3_VAL / amax)

    # 0 11111111 00000000000000000000000 = +INF в FP32
    is_inf = tl.cast(scale, tl.int32, bitcast=True) == 0x7F800000
    # use max possible FP32 number instead of +INF
    scale = tl.where(is_inf, _MAX_FP32_VAL, scale)

    # 1 11111111 00000000000000000000000 - use powers of two as scales
    scale_bits = tl.cast(scale, tl.uint32, bitcast=True)
    scale = tl.cast(scale_bits & 0xFF800000, tl.float32, bitcast=True)

    return scale
