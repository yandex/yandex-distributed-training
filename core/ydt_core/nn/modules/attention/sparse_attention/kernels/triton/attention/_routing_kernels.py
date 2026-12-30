import triton
import triton.language as tl


@triton.jit  # type: ignore[misc]
def _pack_routes(
    starts: tl.tensor,
    tails: tl.tensor,
    lengths: tl.tensor,
    routes: tl.tensor,
    row_stride: tl.tensor,
    slot_stride: tl.tensor,
    tail_stride: tl.tensor,
    length_stride: tl.tensor,
    slots: tl.constexpr,
    width: tl.constexpr,
    block: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    target = routes + row * (width + 3)
    count = tl.full((), 0, tl.int32)
    for start in range(0, width, block):
        slot = start + tl.arange(0, block)
        values = tl.load(
            starts + row * row_stride + slot * slot_stride,
            slot < slots,
            -1,
        )
        valid = values >= 0
        present = valid.to(tl.int32)
        prefix = count + tl.cumsum(present, 0)
        # Valid blocks retain their order at the front. Padding fills from the end.
        destination = tl.where(valid, prefix - 1, width - 1 - (slot - prefix))
        tl.store(target + destination, tl.where(valid, values, -1), slot < width)
        count += tl.sum(present, 0)
    tl.store(target + width, count)
    tl.store(target + width + 1, tl.load(tails + row * tail_stride))
    tl.store(target + width + 2, tl.load(lengths + row * length_stride))


@triton.jit  # type: ignore[misc]
def _route_metadata(  # type: ignore[no-untyped-def]
    route, width: tl.constexpr, ratio: tl.constexpr
):
    count = tl.minimum(tl.maximum(tl.load(route + width), 0), width)
    selected_end = count * ratio
    tail_start = tl.load(route + width + 1)
    tail_length = tl.load(route + width + 2)
    return selected_end, tail_start, selected_end + tail_length


@triton.jit  # type: ignore[misc]
def _route_positions(  # type: ignore[no-untyped-def]
    route,
    slots,
    selected_end,
    tail_start,
    route_end,
    ratio: tl.constexpr,
    num_keys: tl.constexpr,
):
    is_selected = slots < selected_end
    blocks = slots // ratio
    start = tl.load(route + blocks, is_selected, 0)
    position = tl.where(
        is_selected, start + slots % ratio, tail_start + slots - selected_end
    )
    valid = (
        (slots < route_end)
        & (~is_selected | (start >= 0))
        & (position >= 0)
        & (position < num_keys)
    )
    return position, valid
