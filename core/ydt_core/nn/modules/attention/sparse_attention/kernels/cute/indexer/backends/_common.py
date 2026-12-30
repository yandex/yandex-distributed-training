import cutlass as cl
import cutlass.cute as cute
from cutlass import Float32, Int32
from cutlass.base_dsl.typing import Constexpr
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.typing import Pointer
from cutlass.memory import SmemAllocator

_WARPGROUP_SIZE = 128


@cute.jit
def load_weights(
    sm: SmemAllocator,
    tid: Int32,
    src: cute.Tensor,
    first: Int32,
    end: Int32,
    columns: Constexpr[int],
    heads: Constexpr[int],
) -> cute.Tensor:
    weights: cute.Tensor = sm.allocate_tensor(Float32, cute.make_layout(columns))
    if tid < _WARPGROUP_SIZE:
        for part in cl.range_constexpr(columns // _WARPGROUP_SIZE):  # type: ignore[attr-defined]
            qh = part * _WARPGROUP_SIZE + tid
            row = first + qh // heads
            if row < end:
                weights[qh] = Float32(src[row, qh % heads])
            else:
                weights[qh] = Float32(0)
    return weights


@cute.jit
def load_tile(
    atom: cute.CopyAtom,
    src: cute.Tensor,
    dst: cute.Tensor,
    start: cl.Int32,
    barrier: Pointer,
    rows: Constexpr[int],
    dim: Constexpr[int],
) -> None:
    tile = cute.local_tile(cute.domain_offset((start, 0), src), (rows, dim), (0, 0))
    s, g = cpasync.tma_partition(
        atom,
        0,
        cute.make_layout(1),
        cute.group_modes(dst, 0, 2),
        cute.group_modes(tile, 0, 2),
    )
    cute.copy(atom, g, s, tma_bar_ptr=barrier)
