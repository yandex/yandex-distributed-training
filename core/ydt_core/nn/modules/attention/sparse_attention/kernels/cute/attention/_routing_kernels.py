# ruff: noqa: N803, N806, PLR0915, PLR2004

import triton
import triton.language as tl


@triton.jit  # type: ignore[misc]
def _sort_routes(
    Routes: tl.tensor,
    Sorted: tl.tensor,
    SRT: tl.tensor,
    SRS: tl.tensor,
    TOPK: tl.constexpr,
    SORT_BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    slots = tl.arange(0, SORT_BLOCK)
    count = tl.load(Routes + row * SRT + TOPK * SRS)
    starts = tl.load(
        Routes + row * SRT + slots * SRS, mask=slots < TOPK, other=2147483647
    )
    values = tl.where(slots < count, starts, 2147483647)
    previous = tl.gather(values, tl.maximum(slots - 1, 0), 0)
    if tl.sum((values < previous).to(tl.int32), 0) > 0:
        values = tl.sort(values, descending=False)
    tl.store(
        Sorted + row * (TOPK + 3) + slots,
        tl.where(slots < count, values, -1),
        mask=slots < TOPK,
    )
    tl.store(Sorted + row * (TOPK + 3) + TOPK, count)
    tl.store(
        Sorted + row * (TOPK + 3) + TOPK + 1,
        tl.load(Routes + row * SRT + (TOPK + 1) * SRS),
    )
    tl.store(
        Sorted + row * (TOPK + 3) + TOPK + 2,
        tl.load(Routes + row * SRT + (TOPK + 2) * SRS),
    )


@triton.jit  # type: ignore[misc]
def _or_segment(
    a: tl.tensor, b: tl.tensor, c: tl.tensor, d: tl.tensor
) -> tuple[tl.tensor, tl.tensor]:
    return c, tl.where(a == c, b | d, d)


@triton.jit(do_not_specialize=["N"])  # type: ignore[misc]
def prepare_groups(
    R: tl.tensor,
    S: tl.tensor,
    M: tl.tensor,
    C: tl.tensor,
    N: tl.tensor,
    T: tl.constexpr,
    G: tl.constexpr,
    PAD: tl.constexpr,
    P: tl.constexpr,
) -> None:
    """Merge sorted rows by (start, query) and OR the bits for each run.

    The scan resets when the start changes. Only the last lane of a run
    writes its accumulated mask, so start 4 appears exactly once::

        sorted start      0   4   4   8
        query bit        01  01  10  10
        running OR       01  01  11  10
        emitted mask     01   .  11  10
    """
    group = tl.program_id(0)
    SENTINEL: tl.constexpr = 2147483647 // P
    if G == 5:
        y = tl.arange(0, 4 * PAD)
        owner = y // PAD
        row = group * G + owner
        slot = tl.where(owner % 2 == 0, y % PAD, PAD - 1 - y % PAD)
        count = tl.load(R + row * (T + 3) + T, row < N, other=0)
        start = tl.load(
            R + row * (T + 3) + slot,
            (slot < T) & (row < N) & (slot < count),
            other=SENTINEL,
        )
        packed = start * P + owner
        for level in tl.static_range(1, 3):
            width = (1 << level) * PAD
            if level > 1:
                reverse = tl.where(y >= 2 * PAD, y ^ (2 * PAD - 1), y)
                packed = tl.gather(packed, reverse, 0)
            for step in tl.static_range(PAD.bit_length() - 1 + level):
                distance = (width // 2) >> step
                partner = tl.gather(packed, y ^ distance, 0)
                packed = tl.where(
                    (y & distance) == 0,
                    tl.minimum(packed, partner),
                    tl.maximum(packed, partner),
                )
        row5 = group * G + 4
        slot5 = 4 * PAD - 1 - y
        count5 = tl.load(R + row5 * (T + 3) + T, row5 < N, other=0)
        start5 = tl.load(
            R + row5 * (T + 3) + slot5,
            (slot5 < T) & (row5 < N) & (slot5 < count5),
            other=SENTINEL,
        )
        fifth = start5 * P + 4
        packed = tl.cat(packed, fifth)
        x = tl.arange(0, 8 * PAD)
        for step in tl.static_range(PAD.bit_length() + 2):
            distance = (4 * PAD) >> step
            partner = tl.gather(packed, x ^ distance, 0)
            packed = tl.where(
                (x & distance) == 0,
                tl.minimum(packed, partner),
                tl.maximum(packed, partner),
            )
    else:
        x = tl.arange(0, P * PAD)
        owner = x // PAD
        row = group * G + owner
        slot = tl.where(owner % 2 == 0, x % PAD, PAD - 1 - x % PAD)
        count = tl.load(R + row * (T + 3) + T, (row < N) & (owner < G), other=0)
        start = tl.load(
            R + row * (T + 3) + slot,
            (slot < T) & ((row < N) & (owner < G)) & (slot < count),
            other=SENTINEL,
        )
        packed = start * P + owner
        for level in tl.static_range(1, P.bit_length()):
            width = (1 << level) * PAD
            if level > 1:
                reverse = tl.where(
                    (x // (width // 2)) % 2 != 0, x ^ (width // 2 - 1), x
                )
                packed = tl.gather(packed, reverse, 0)
            for step in tl.static_range(PAD.bit_length() - 1 + level):
                distance = (width // 2) >> step
                partner = tl.gather(packed, x ^ distance, 0)
                packed = tl.where(
                    (x & distance) == 0,
                    tl.minimum(packed, partner),
                    tl.maximum(packed, partner),
                )
    starts = packed // P
    owners = packed % P
    _, bits = tl.associative_scan((starts, 1 << owners), 0, _or_segment)
    next_start = tl.gather(starts, tl.minimum(x + 1, P * PAD - 1), 0)
    last = ((next_start != starts) | (x == P * PAD - 1)) & (starts < SENTINEL)
    offset = tl.cumsum(last.to(tl.int32)) - 1
    tl.store(S + group * (G * T) + offset, starts, last)
    tl.store(M + group * (G * T) + offset, bits, last)
    tl.store(C + group, tl.sum(last.to(tl.int32), 0))


@triton.jit(do_not_specialize=["ROWS"])  # type: ignore[misc]
def delta_kernel(
    Out: tl.tensor,
    G: tl.tensor,
    Delta: tl.tensor,
    H: tl.constexpr,
    D: tl.constexpr,
    OS0: tl.tensor,
    OS1: tl.tensor,
    OS2: tl.tensor,
    GS0: tl.tensor,
    GS1: tl.tensor,
    GS2: tl.tensor,
    B: tl.constexpr,
    ROWS: tl.tensor,
    int64_index_cast: tl.constexpr,
) -> None:
    index_dtype: tl.constexpr = tl.int64 if int64_index_cast else tl.int32
    rows = tl.program_id(0).to(index_dtype) * 16 + tl.arange(0, 16)
    i = rows[:, None]
    token = i // H
    head = i % H
    d = tl.arange(0, B)[None, :]
    valid = (i < ROWS) & (d < D)
    o = tl.load(Out + token * OS0 + head * OS1 + d * OS2, valid, 0).to(tl.float32)
    g = tl.load(G + token * GS0 + head * GS1 + d * GS2, valid, 0).to(tl.float32)
    tl.store(Delta + rows, tl.sum(o * g, 1), rows < ROWS)
