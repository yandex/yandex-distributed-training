# ruff: noqa: N803, PLR2004
# mypy: disable-error-code="no-untyped-def,misc"

import torch
import triton
import triton.language as tl

type ClipBounds = tuple[float | None, float | None, float | None, float | None]


@triton.jit
def _quantize_weights(x):
    # Match the weight loader's minimum amax, including for all-zero blocks.
    amax = tl.maximum(tl.max(tl.abs(x), 1).to(tl.float32), 1.0e-4)
    raw = amax * (1.0 / 448.0)
    bits = raw.to(tl.int32, bitcast=True)
    exponent = (bits >> 23) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    # The power-of-two scale already bounds finite weights by 448.
    inv = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    q = (x.to(tl.float32) * inv[:, None]).to(tl.float8e4nv)
    return q, exponent.to(tl.uint8), scale


@triton.jit
def _scale_offset(row, block, K: tl.constexpr):
    # A 128-row by 4-scale tile is stored as [32, 4, 4], with row % 32 first.
    tile = (row // 128) * (K // 128) + block // 4
    return tile * 512 + (row % 32) * 16 + (row % 128 // 32) * 4 + block % 4


@triton.jit
def _weights(
    W,
    U,
    DATA,
    SCALES,
    K: tl.constexpr,
    N: tl.constexpr,
    PAIR: tl.constexpr,
    DEQUANT: tl.constexpr,
    BN: tl.constexpr,
):
    expert = tl.program_id(2).to(tl.int64)
    projections: tl.constexpr = 2 if PAIR else 1
    if DEQUANT:
        col_tile = tl.program_id(0)
        block = tl.program_id(1) % (K // 32)
        side = tl.program_id(1) // (K // 32)
    else:
        block = tl.program_id(0)
        col_tile = tl.program_id(1) % (N // BN)
        side = tl.program_id(1) // (N // BN)
    k = block * 32 + tl.arange(0, 32)
    n = col_tile * BN + tl.arange(0, BN)
    src = expert * K * N + k[:, None] * N + n[None, :]
    if PAIR and side == 1:
        x = tl.load(U + src)
    else:
        x = tl.load(W + src)
    data, exponent, scale = _quantize_weights(tl.trans(x))
    if DEQUANT:
        value = tl.trans(data.to(tl.float32) * scale[:, None])
        dst = (expert * K + k[:, None]) * (projections * N) + side * N + n[None, :]
        tl.store(DATA + dst, value)
    else:
        index = expert * projections + side
        tl.store(DATA + (index * N + n[:, None]) * K + k[None, :], data)
        tl.store(SCALES + index * (N * K // 32) + _scale_offset(n, block, K), exponent)


def _prepare_weights(
    weight: torch.Tensor, second: torch.Tensor | None, *, dequant: bool
) -> tuple[torch.Tensor, torch.Tensor | None]:
    weight = weight.contiguous()
    pair = second is not None
    second = second.contiguous() if second is not None else weight
    e, k, n = weight.shape
    cols = 2 * n if pair else n
    bn = 128 if dequant and not pair else 64
    if dequant:
        data = weight.new_empty((e, k, cols))
        _weights[(n // bn, k // 32 * (cols // n), e)](
            weight, second, data, data, k, n, pair, True, bn, num_warps=1
        )
        return data, None
    data = weight.new_empty((e, cols, k), dtype=torch.float8_e4m3fn)
    scales = weight.new_empty((e, cols * k // 32), dtype=torch.uint8)
    _weights[(k // 32, cols // bn, e)](
        weight, second, data, scales, k, n, pair, False, bn, num_warps=1
    )
    return data, scales.view(torch.float8_e8m0fnu).view(
        e, cols // 128, k // 128, 32, 4, 4
    )


def quantize_weights(
    weight: torch.Tensor, second: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    data, scales = _prepare_weights(weight, second, dequant=False)
    assert scales is not None
    return data, scales


def dequantize_weights(
    weight: torch.Tensor, second: torch.Tensor | None = None
) -> torch.Tensor:
    return _prepare_weights(weight, second, dequant=True)[0]


@triton.jit
def _metadata(CU, R, L, E: tl.constexpr, T: tl.constexpr, STEPS: tl.constexpr):
    tile = tl.program_id(0) * 64 + tl.arange(0, 64)
    lo = tl.full((64,), 0, tl.int32)
    hi = tl.full((64,), E, tl.int32)
    for _ in range(STEPS):
        mid = (lo + hi) // 2
        move = (mid < E) & (tl.load(CU + mid, mid < E, 0) // 128 + mid <= tile)
        lo = tl.where(lo < hi, tl.where(move, mid + 1, lo), lo)
        hi = tl.where(move, hi, mid)
    e = tl.maximum(0, lo - 1)
    st = tl.load(CU + e)
    end = tl.load(CU + e + 1)
    r = st + (tile - st // 128 - e) * 128
    tl.store(R + tile, r, tile < T)
    tl.store(L + tile, tl.minimum(128, tl.maximum(0, end - r)), tile < T)


@torch.library.custom_op("ydt_mxfp8_trtllm::varlen_layout", mutates_args=())
def layout(m: int, cu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Map each physical scale tile to its first logical row and number of live rows."""
    # QuACK pads only scale storage. Expert e starts at tile cu[e] // 128 + e,
    # leaving room for its predecessor's partial tile without padding the GEMM input.
    tiles = triton.cdiv(m, 128) + cu.shape[0] - 2
    r = cu.new_empty(tiles)
    n = torch.empty_like(r)
    _metadata[(triton.cdiv(tiles, 64),)](
        cu,
        r,
        n,
        cu.shape[0] - 1,
        tiles,
        triton.next_power_of_2(cu.shape[0]).bit_length(),
    )
    return r, n


@layout.register_fake
def _layout_fake(m: int, cu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    size = (m + 127) // 128 + cu.shape[0] - 2
    return cu.new_empty(size), cu.new_empty(size)


@triton.jit
def _quantize_activation(v, GATED: tl.constexpr = False):
    # Inputs and fused SwiGLU use distinct zero-block encodings in the rollout kernels.
    a = tl.max(tl.abs(v), 1)
    raw = a * (1.0 / 448.0)
    bits = raw.to(tl.int32, bitcast=True)
    e = tl.minimum((bits >> 23) + ((bits & 0x7FFFFF) != 0).to(tl.int32), 254)
    e = tl.where((bits >> 23 == 0) & ((bits & 0x7FFFFF) <= 0x400000), 0, e)
    if GATED:
        e = tl.where(a == 0.0, 127, e)
    inv = ((254 - e) << 23).to(tl.float32, bitcast=True)
    if not GATED:
        inv = tl.where(e == 0, 0.0, inv)
    sc = tl.where(e == 0, 2.0**-127, (e << 23).to(tl.float32, bitcast=True))
    q = tl.minimum(tl.maximum(v * inv[:, None], -448.0), 448.0).to(tl.float8e4nv)
    return q, e, sc


@triton.jit
def clip_branch(x, lower: tl.constexpr, upper: tl.constexpr):
    if lower is not None:
        x = tl.maximum(x, lower)
    if upper is not None:
        x = tl.minimum(x, upper)
    return x


@triton.jit
def _swiglu_quantize(
    X,
    R,
    L,
    Q,
    S,
    D,
    H: tl.constexpr,
    STR: tl.constexpr,
    ACT_MIN: tl.constexpr,
    ACT_MAX: tl.constexpr,
    LINEAR_MIN: tl.constexpr,
    LINEAR_MAX: tl.constexpr,
    SAVE: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    p = tl.program_id(0) * BM
    tile = p // 128
    sub = p % 128
    n = tl.load(L + tile)
    if sub >= n:
        return
    r = tl.load(R + tile).to(tl.int64) + sub + tl.arange(0, BM)
    c = tl.program_id(1) * BK + tl.arange(0, BK)
    j = tl.program_id(1) * (BK // 32) + tl.arange(0, BK // 32)
    active = (sub + tl.arange(0, BM) < n)[:, None] & (c < H)[None, :]
    sr = (p + tl.arange(0, BM))[:, None].to(tl.int64)
    pos = _scale_offset(sr, j[None, :], H)
    v = tl.load(X + r[:, None] * STR + c[None, :], active, 0.0).to(tl.float32)
    u = tl.load(X + r[:, None] * STR + c[None, :] + H, active, 0.0).to(tl.float32)
    v = clip_branch(v, ACT_MIN, ACT_MAX)
    u = clip_branch(u, LINEAR_MIN, LINEAR_MAX)
    v = v * tl.sigmoid(v) * u
    q, e, s = _quantize_activation(tl.reshape(v, (BM * BK // 32, 32)), True)
    tl.store(Q + r[:, None] * H + c[None, :], tl.reshape(q, (BM, BK)), active)
    tl.store(S + pos, tl.reshape(e, (BM, BK // 32)), j[None, :] < H // 32)
    if SAVE:
        tl.store(
            D + r[:, None] * H + c[None, :],
            tl.reshape(q.to(tl.float32) * s[:, None], (BM, BK)),
            active,
        )


def pack_swiglu(
    x: torch.Tensor,
    r: torch.Tensor,
    lengths: torch.Tensor,
    bounds: ClipBounds,
    save: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    m, st = x.shape
    h = st // 2
    q = x.new_empty((m, h), dtype=torch.float8_e4m3fn)
    s = x.new_empty((1, r.numel(), h // 128, 32, 4, 4), dtype=torch.uint8)
    d = x.new_empty((m, h), dtype=torch.bfloat16) if save else None
    _swiglu_quantize[(r.numel() * 16, triton.cdiv(h, 256))](
        x,
        r,
        lengths,
        q,
        s,
        d,
        h,
        st,
        *bounds,
        save,
        8,
        256,
        enable_fp_fusion=False,
    )
    return q, s.view(torch.float8_e8m0fnu), d


@triton.jit
def _quantize_tokens(X, Q, S, D, SAVE: tl.constexpr, H: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, B)
    x = tl.load(X + r * H + c, c < H, 0.0).to(tl.float32)
    q, e, s = _quantize_activation(tl.reshape(x, (B // 32, 32)))
    tl.store(Q + r * H + c, tl.reshape(q, (B,)), c < H)
    j = tl.arange(0, B // 32)
    tl.store(S + r * (H // 32) + j, e, j < H // 32)
    if SAVE:
        tl.store(D + r * H + c, tl.reshape(q.to(tl.float32) * s[:, None], (B,)), c < H)


@triton.jit
def _scatter_scale(S, Y, R, L, IDX, H: tl.constexpr, B: tl.constexpr):
    tile = tl.program_id(0)
    pr = tile * 128 + tl.arange(0, 128)
    j = tl.arange(0, B)
    ii = tl.load(R + tile) + tl.arange(0, 128)
    ok = tl.arange(0, 128) < tl.load(L + tile)
    tok = tl.load(IDX + ii, ok, 0).to(tl.int64)
    sf = tl.load(
        S + tok[:, None] * (H // 32) + j[None, :],
        ok[:, None] & (j < H // 32)[None, :],
        0,
    )
    pos = _scale_offset(pr[:, None].to(tl.int64), j[None, :], H)
    tl.store(Y + pos, sf, (j < H // 32)[None, :])


def tokenize(
    x: torch.Tensor,
    idx: torch.Tensor,
    r: torch.Tensor,
    lengths: torch.Tensor,
    save: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Quantize each token once and assemble payload and scales in expert order."""
    t, h = x.shape
    q = x.new_empty(x.shape, dtype=torch.float8_e4m3fn)
    s = x.new_empty((t, h // 32), dtype=torch.uint8)
    a = torch.empty_like(x) if save else None
    _quantize_tokens[(t,)](x, q, s, a, save, h, triton.next_power_of_2(h))
    sx = x.new_empty((1, r.numel(), h // 128, 32, 4, 4), dtype=torch.uint8)
    _scatter_scale[(r.numel(),)](
        s, sx, r, lengths, idx, h, triton.next_power_of_2(h // 32)
    )
    # Copy eight payload bytes per index operation under torch.compile.
    return (
        torch.index_select(q.view(torch.int64), 0, idx).view(torch.float8_e4m3fn),
        sx.view(torch.float8_e8m0fnu),
        a,
    )
