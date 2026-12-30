# mypy: disable-error-code="attr-defined,index,no-any-return,operator"

import cutlass as cl
from cutlass import BFloat16, Int32, cute
from cutlass.base_dsl.typing import Constexpr
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.typing import Shape
from cutlass.memory import SmemAllocator


@cute.jit
def attention_grid(
    query: cute.Tensor, key: cute.Tensor, queries: Constexpr[int], heads: Constexpr[int]
) -> Shape:
    return (
        cute.ceil_div(query.shape[0], queries),
        key.shape[1],
        cute.ceil_div(query.shape[1] // key.shape[1], heads),
    )


@cute.jit
def shared_tile(sm: SmemAllocator, tile: cute.ComposedLayout) -> cute.Tensor:
    return sm.allocate_tensor(
        BFloat16, tile.outer, byte_alignment=128, swizzle=tile.inner
    )


@cute.jit
def transpose(tensor: cute.Tensor) -> cute.Tensor:
    return cute.make_tensor(tensor.iterator, cute.select(tensor.layout, mode=[1, 0]))


@cute.jit
def copy_eight(
    src: cute.Tensor,
    dst: cute.Tensor,
    pos: cl.Int32,
    kv_head: cl.Int32,
    row: cl.Int32,
    dd: cl.Int32,
    valid: cl.Boolean,
    int64_index_cast: Constexpr[bool],
) -> None:
    index_dtype = cl.Int64 if int64_index_cast else cl.Int32
    token = index_dtype(pos)

    # Inputs are compact and 16-byte aligned. Every supported head has a multiple of eight BF16 elements.
    atom = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
        BFloat16,
        num_bits_per_copy=128,
    )
    target = cute.make_tensor(
        dst.iterator + cute.assume(dst.layout((row, dd)), divby=8),
        cute.make_layout(8),
    )
    source = cute.make_tensor(
        src.iterator
        + cute.assume(token * src.stride[0] + kv_head * src.stride[1] + dd, divby=8),
        cute.make_layout(8),
    )

    pred = cute.make_rmem_tensor((1,), cl.Boolean)
    pred[0] = valid
    cute.copy(
        atom,
        source,
        target,
        pred=cute.make_tensor(pred.iterator, cute.make_layout(8, stride=0)),
    )


@cute.jit
def query_coords(
    tile_row: cl.Int32,
    tokens: cl.Int32,
    gqa: Constexpr[int],
    queries: Constexpr[int],
    heads: Constexpr[int],
) -> tuple[Int32, Int32, cl.Boolean]:
    """Map a matrix row to a query and a global query head.

    With 16 query heads, 2 K/V heads and 8 heads per tile, the block
    for K/V head 1 starts with these rows::

        tile row       0   1  ...   7 |  8   9  ...  15
        query         q0  q0  ...  q0 | q1  q1  ...  q1
        query head     8   9  ...  15 |  8   9  ...  15

    All eight rows for one query test the same membership bit.
    """
    group, kv_head, head_block = cute.arch.block_idx()
    query = group * queries + tile_row // heads
    head = head_block * heads + tile_row % heads
    valid = (tile_row < queries * heads) & (query < tokens) & (head < gqa)
    return query, kv_head * gqa + head, valid


@cute.jit
def load_queries(
    tiles: tuple[tuple[cute.Tensor, cute.Tensor], ...],
    gqa: Constexpr[int],
    queries: Constexpr[int],
    heads: Constexpr[int],
    rows: Constexpr[int],
    threads: Constexpr[int],
    int64_index_cast: Constexpr[bool],
) -> None:
    tid, _, _ = cute.arch.thread_idx()
    shape = tiles[0][0].shape
    tokens, dim = shape[0], shape[2]

    for item in cl.range_constexpr(rows * dim // (threads * 8)):
        offset = (item * threads + tid) * 8
        tile_row, feature = offset // dim, offset % dim
        query, head, valid = query_coords(tile_row, tokens, gqa, queries, heads)
        for i in cl.range_constexpr(len(tiles)):
            src, dst = tiles[i]
            copy_eight(
                src, dst, query, head, tile_row, feature, valid, int64_index_cast
            )
