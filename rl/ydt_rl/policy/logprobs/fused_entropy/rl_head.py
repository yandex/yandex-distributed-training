# mypy: ignore-errors
"""V3.5 RL head: per-token log probability and optional entropy with QuACK/CuTe.

Inputs are contiguous CUDA tensors: x[N, D] and w[V, D] in BF16, labels[N]
in int64. N is the number of flattened token rows. D and the backward chunk
size must be positive multiples of 8; N and V do not require padding.
Outputs are FP32 vectors of length N. For each token:
    q = fp32_accumulate(x @ w.T); z = q / temperature
    lse = logsumexp(z); p = exp(z - lse)
    log_prob = z[label] - lse
    entropy = log(sum(exp(z - max(z)))) - sum(p * (z - max(z)))
    dq = (grad_lp * (one_hot - p) - grad_h * p * (z - lse + entropy)) / temperature

Modes: none omits entropy; metric returns non-differentiable entropy; loss
allows gradients from both outputs. Temperature is constant and only
first-order gradients are supported.

Forward projects all N rows in one GEMM. Its epilogue reduces FP32 logits
to statistics per 256-column vocab tile; a second kernel merges those
statistics. Entropy uses a centered moment to limit cancellation. Vocab
tails are masked before the reductions. No [N, V] logits buffer is stored.

Backward recomputes logits in chunks and writes their gradients directly
to a reusable BF16 dQ buffer. Each chunk runs recompute and the requested
dX and dW GEMMs.
dX is BF16. Multiple chunks accumulate dW in FP32 and cast once to BF16;
a single chunk writes dW directly in BF16. dQ is released before that cast.
QuACK may allocate an additional FP32 workspace for dX SERIAL split-K.

backward_seq_chunk_size defaults to 4096 and affects backward only.
Forward statistics use two FP32 [N, ceil(V / 256)] buffers, or three when
entropy is requested. gemm_policy selects GEMM tiles, clusters and dX splits
using compact Hopper/Blackwell rules or conservative defaults on other GPUs.
"""

import hashlib
import math
import operator
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, overload

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, const_expr
from quack.cache import jit_cache
from quack.compile_utils import make_fake_stream, make_fake_tensor
from quack.epilogue.frontend import EpiMod, gemm_epilogue
from quack.epilogue.library import identity_epi
from quack.epilogue.math import F2, pexp
from quack.epilogue.ops import (
    ColVecLoad,
    ColVecReduce,
    ColVecSelect,
    EpiContext,
    EpiOp,
    GroupedColStatsBase,
    GroupedColStatsOut,
    Scalar,
)
from quack.gemm import SplitKMode
from quack.reduce import warp_reduce
from torch.autograd.function import once_differentiable

from .gemm_policy import select_gemm

type EpilogueValue = cute.Numeric | F2

VOCAB_TILE_N = 256  # Fixed column width of the projection statistics tiles.
DEFAULT_BACKWARD_SEQ_CHUNK_SIZE = 4096  # Default chunk length in token rows.
# File changes invalidate our finalizer cache; QuACK manages GEMM cache keys.
SOURCE_FINGERPRINT = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


# Epilogue values are either scalar FP32 or Blackwell packed FP32 pairs (F2).
def mask_vocab_tail(
    value: EpilogueValue, column: EpilogueValue, vocab_size: Float32, fill: float = 0.0
) -> EpilogueValue:
    if isinstance(value, tuple):
        return F2(
            *(
                Float32(cutlass.select_(c < vocab_size, v, Float32(fill)))
                for v, c in zip(value, column, strict=True)
            )
        )
    return Float32(cutlass.select_(column < vocab_size, value, Float32(fill)))


def target_indicator(column: EpilogueValue, label: EpilogueValue) -> EpilogueValue:
    if isinstance(column, tuple):
        return F2(*(Float32(c == y) for c, y in zip(column, label, strict=True)))
    return Float32(column == label)


class VocabColumns(Scalar):
    """Generate vocab indices in registers for masking and target lookup."""

    fn_port = "value"

    @cute.jit
    def begin(
        self, gemm: Any, param: Any, smem_tensor: cute.Tensor | None, ctx: EpiContext
    ) -> tuple[cute.Tensor, cutlass.Int32]:
        coords = ctx.partition_for_epilogue_fn(cute.make_identity_tensor((ctx.tile_M, ctx.tile_N)))
        return coords, ctx.tile_coord_mnkl[1] * ctx.tile_N

    @cute.jit
    def begin_loop(
        self, gemm: Any, state: tuple[cute.Tensor, cutlass.Int32], epi_coord: cute.IntTuple
    ) -> cute.Tensor:
        coords = state[0][None, None, None, epi_coord[0], epi_coord[1]]
        columns = cute.make_rmem_tensor(coords.shape, Float32)
        for i in cutlass.range(cute.size(columns), unroll_full=True):
            columns[i] = Float32(coords[i][1] + state[1])
        return columns


class TileMax(GroupedColStatsBase):
    """Raw FP32-logit maximum over valid vocab columns of a tile."""

    combine = "max"

    def host_validate(self, value: int, *, tile_N: int, **kwargs: object) -> None:  # noqa: N803
        # The base validator requires vocab % tile_N == 0; our masked tail does not.
        assert isinstance(value, int) and value == tile_N

    @cute.jit
    def stat_value(self, total: Float32, group_cols: int) -> Float32:
        return total


class TileMaxOut(GroupedColStatsOut):
    def host_validate(
        self,
        value: torch.Tensor,
        *,
        m: int,
        n: int,
        tile_N: int,  # noqa: N803
        batch: int | None,
        **kwargs: object,
    ) -> None:
        # Include the final partial tile when vocab size is not a multiple of tile_N.
        assert batch is None
        assert tuple(value.shape) == (m, (n + tile_N - 1) // tile_N)
        assert value.dtype == torch.float32


def max_prepass(acc: EpilogueValue, column: EpilogueValue, vocab_size: Float32) -> dict[str, EpilogueValue]:
    return {"tile_max_raw": mask_vocab_tail(acc, column, vocab_size, -math.inf)}


def make_projection_epilogue(with_entropy: bool) -> EpiMod:
    tile_max_op = TileMax("tile_max_raw")
    labels = ColVecLoad("labels")
    reductions = {"sum_exp": ColVecReduce("sum_exp")}
    if with_entropy:
        reductions["centered_moment"] = ColVecReduce("centered_moment")

    @gemm_epilogue(
        ops={"tile_max_raw": tile_max_op, "column": VocabColumns("column")},
        prepass=max_prepass,
        prepass_outs=("tile_max_raw",),
        reduces=reductions,
        outs={"target_logit": ColVecSelect("target_logit", idx_op=labels)},
        extra_ops=(TileMaxOut("max_out", tile_max_op), labels),
    )
    def epilogue(
        acc: EpilogueValue,
        tile_max_raw: EpilogueValue,
        column: EpilogueValue,
        inv_temperature: Float32,
        vocab_size: Float32,
    ) -> dict[str, EpilogueValue]:
        z = acc * inv_temperature
        shifted = z - tile_max_raw * inv_temperature
        shifted_exp = mask_vocab_tail(pexp(shifted), column, vocab_size)
        outputs = {"sum_exp": shifted_exp, "target_logit": z}
        if with_entropy:
            # Center on the tile maximum to avoid cancellation in LSE - E[z].
            outputs["centered_moment"] = shifted_exp * shifted
        return outputs

    return epilogue


def make_logit_grad_epilogue(with_entropy: bool) -> EpiMod:
    loads: dict[str, EpiOp] = {name: ColVecLoad(name) for name in ("labels", "lse", "grad_lp")}
    loads["column"] = VocabColumns("column")
    if with_entropy:
        loads["entropy"] = ColVecLoad("entropy")
        loads["grad_h"] = ColVecLoad("grad_h")

        def epilogue(
            acc: EpilogueValue,
            column: EpilogueValue,
            labels: EpilogueValue,
            lse: EpilogueValue,
            entropy: EpilogueValue,
            grad_lp: EpilogueValue,
            grad_h: EpilogueValue,
            inv_temperature: Float32,
            vocab_size: Float32,
        ) -> dict[str, EpilogueValue]:
            z = acc * inv_temperature
            p = pexp(z - lse)
            grad = grad_lp * (target_indicator(column, labels) - p)
            grad = grad - grad_h * p * (z - lse + entropy)
            return {"D": mask_vocab_tail(grad * inv_temperature, column, vocab_size)}
    else:

        def epilogue(
            acc: EpilogueValue,
            column: EpilogueValue,
            labels: EpilogueValue,
            lse: EpilogueValue,
            grad_lp: EpilogueValue,
            inv_temperature: Float32,
            vocab_size: Float32,
        ) -> dict[str, EpilogueValue]:
            p = pexp(acc * inv_temperature - lse)
            grad = grad_lp * (target_indicator(column, labels) - p)
            return {"D": mask_vocab_tail(grad * inv_temperature, column, vocab_size)}

    return gemm_epilogue(ops=loads)(epilogue)


projection_lp_epilogue = make_projection_epilogue(False)
projection_entropy_epilogue = make_projection_epilogue(True)
logprob_grad_epilogue = make_logit_grad_epilogue(False)
entropy_grad_epilogue = make_logit_grad_epilogue(True)


@gemm_epilogue()
def accumulate_dw_epilogue(acc: EpilogueValue, c: EpilogueValue) -> dict[str, EpilogueValue]:
    # QuACK binds `c` to C: the same FP32 buffer used for the dW output.
    return {"D": acc + c}


# Merge vocab-tile statistics with one warp per token, four tokens per CTA.
@cute.kernel
def finalize_stats_kernel(
    tile_max_raw: cute.Tensor,
    sum_exp: cute.Tensor,
    centered_moment: cute.Tensor,
    target_logit: cute.Tensor,
    log_prob: cute.Tensor,
    lse: cute.Tensor,
    entropy: cute.Tensor,
    inv_temperature: Float32,
    with_entropy: cutlass.Constexpr,
) -> None:
    tid = cute.arch.thread_idx()[0]
    row = cute.arch.block_idx()[0] * 4 + tid // 32
    lane = tid % 32
    if row < log_prob.shape[0]:
        row_max = Float32(-math.inf)
        for i in cutlass.range_constexpr(cute.ceil_div(tile_max_raw.shape[1], 32)):
            col = i * 32 + lane
            if col < tile_max_raw.shape[1]:
                row_max = cute.arch.fmax(row_max, tile_max_raw[row, col] * inv_temperature)
        row_max = warp_reduce(row_max, cute.arch.fmax, dtype=Float32)
        row_sum_exp, row_centered_moment = Float32(0), Float32(0)
        for i in cutlass.range_constexpr(cute.ceil_div(tile_max_raw.shape[1], 32)):
            col = i * 32 + lane
            if col < tile_max_raw.shape[1]:
                shift = tile_max_raw[row, col] * inv_temperature - row_max
                rescale = cute.math.exp(shift, fastmath=True)
                row_sum_exp += sum_exp[row, col] * rescale
                if const_expr(with_entropy):
                    # Move the tile-centered moment to the maximum of the row.
                    row_centered_moment += (centered_moment[row, col] + shift * sum_exp[row, col]) * rescale
        row_sum_exp = warp_reduce(row_sum_exp, operator.add, dtype=Float32)
        if const_expr(with_entropy):
            row_centered_moment = warp_reduce(row_centered_moment, operator.add, dtype=Float32)
        if lane == 0:
            log_sum_exp = cute.math.log(row_sum_exp, fastmath=True)
            row_lse = row_max + log_sum_exp
            lse[row] = row_lse
            log_prob[row] = target_logit[row] - row_lse
            if const_expr(with_entropy):
                entropy[row] = log_sum_exp - row_centered_moment / row_sum_exp


@cute.jit
def launch_finalize_stats(
    tile_max_raw: cute.Tensor,
    sum_exp: cute.Tensor,
    centered_moment: cute.Tensor,
    target_logit: cute.Tensor,
    log_prob: cute.Tensor,
    lse: cute.Tensor,
    entropy: cute.Tensor,
    inv_temperature: Float32,
    with_entropy: cutlass.Constexpr,
    stream: cuda.CUstream,
) -> None:
    finalize_stats_kernel(
        tile_max_raw,
        sum_exp,
        centered_moment,
        target_logit,
        log_prob,
        lse,
        entropy,
        inv_temperature,
        with_entropy,
    ).launch(grid=(cute.ceil_div(log_prob.shape[0], 4), 1, 1), block=(128, 1, 1), stream=stream)


@jit_cache
def compile_finalize_stats(
    num_vocab_tiles: int, with_entropy: bool, source_fingerprint: str
) -> Callable[..., None]:
    # Specialize on vocab tiles and entropy mode; token count remains dynamic.
    # The source hash invalidates cached code even when the ABI is unchanged.
    partials = make_fake_tensor(Float32, (cute.sym_int(), num_vocab_tiles), divisibility=1)
    outputs = make_fake_tensor(Float32, (cute.sym_int(),), divisibility=1)
    targets = make_fake_tensor(Float32, (cute.sym_int(),), divisibility=1)
    return cute.compile(
        launch_finalize_stats,
        partials,
        partials,
        partials,
        targets,
        outputs,
        outputs,
        outputs,
        Float32(1),
        with_entropy,
        make_fake_stream(),
        options="--enable-tvm-ffi",
    )


def finalize_stats(
    tile_max_raw: torch.Tensor,
    sum_exp: torch.Tensor,
    centered_moment: torch.Tensor | None,
    target_logit: torch.Tensor,
    log_prob: torch.Tensor,
    lse: torch.Tensor,
    entropy: torch.Tensor | None,
    inv_temperature: float,
) -> None:
    with_entropy = entropy is not None
    # Unused arguments need valid tensors at the FFI boundary; their code is compiled out.
    compile_finalize_stats(tile_max_raw.shape[1], with_entropy, SOURCE_FINGERPRINT)(
        tile_max_raw,
        sum_exp,
        centered_moment if with_entropy else sum_exp,
        target_logit,
        log_prob,
        lse,
        entropy if with_entropy else lse,
        inv_temperature,
    )


def round8(size: int) -> int:
    return (size + 7) // 8 * 8


@overload
def chunk_vector(tensor: None, start: int, stop: int) -> None: ...


@overload
def chunk_vector(tensor: torch.Tensor, start: int, stop: int) -> torch.Tensor: ...


def chunk_vector(tensor: torch.Tensor | None, start: int, stop: int) -> torch.Tensor | None:
    """Return a four-element-aligned [1, tokens] view for QuACK ColVecLoad."""
    if tensor is None:
        return None
    chunk = tensor[start:stop].contiguous()
    # contiguous() can retain an unaligned storage offset from an upstream view.
    if chunk.data_ptr() % (4 * chunk.element_size()):
        chunk = chunk.clone()
    return chunk.view(1, -1)


def project_stats(
    x: torch.Tensor,
    w: torch.Tensor,
    labels: torch.Tensor,
    tile_max_raw: torch.Tensor,
    sum_exp: torch.Tensor,
    centered_moment: torch.Tensor | None,
    target_logit: torch.Tensor,
    temperature: float,
    vocab_size: int,
) -> None:
    epilogue = projection_entropy_epilogue if centered_moment is not None else projection_lp_epilogue
    args: dict[str, int | float | torch.Tensor | None] = {
        "tile_max_raw": VOCAB_TILE_N,
        "column": 0,
        "inv_temperature": 1.0 / temperature,
        "vocab_size": float(vocab_size),
        "labels": labels,
        "max_out": tile_max_raw,
        "sum_exp": sum_exp,
        "target_logit": target_logit,
    }
    if centered_moment is not None:
        args["centered_moment"] = centered_moment
    # column=0 is a protocol placeholder: VocabColumns generates actual coordinates.
    config, _ = select_gemm("projection", x.shape[0], x.shape[1], w.shape[0], x.device.index)
    if config.tile_n != VOCAB_TILE_N:
        raise ValueError(f"projection requires tile_N={VOCAB_TILE_N}, got {config.tile_n}")
    epilogue.gemm(
        x,
        w,
        None,
        epi_args=args,
        tile_M=config.tile_m,
        tile_N=config.tile_n,
        cluster_M=config.cluster_m,
        cluster_N=config.cluster_n,
    )


def recompute_logit_grad(
    x: torch.Tensor,
    w: torch.Tensor,
    labels: torch.Tensor,
    lse: torch.Tensor,
    entropy: torch.Tensor | None,
    grad_lp: torch.Tensor,
    grad_h: torch.Tensor | None,
    dq: torch.Tensor,
    temperature: float,
    vocab_size: int,
) -> None:
    args: dict[str, int | float | torch.Tensor | None] = {
        "column": 0,
        "labels": labels,
        "lse": lse,
        "grad_lp": grad_lp,
        "inv_temperature": 1.0 / temperature,
        "vocab_size": float(vocab_size),
    }
    if grad_h is not None:
        epilogue = entropy_grad_epilogue
        args.update(entropy=entropy, grad_h=grad_h)
    else:
        epilogue = logprob_grad_epilogue
    config, _ = select_gemm("recompute", x.shape[0], x.shape[1], w.shape[0], x.device.index)
    epilogue.gemm(
        x,
        w,
        dq,
        epi_args=args,
        tile_M=config.tile_m,
        tile_N=config.tile_n,
        cluster_M=config.cluster_m,
        cluster_N=config.cluster_n,
    )


def input_grad(dq: torch.Tensor, w: torch.Tensor, dx: torch.Tensor) -> None:
    # QuACK owns the FP32 partials workspace when SERIAL split-K is enabled.
    config, split = select_gemm("dx", dx.shape[0], dx.shape[1], dq.shape[1], dq.device.index)
    identity_epi.gemm(
        dq,
        w,
        dx,
        epi_args={},
        b_kn=True,
        split_k=split,
        split_k_mode=SplitKMode.SERIAL,
        tile_M=config.tile_m,
        tile_N=config.tile_n,
        cluster_M=config.cluster_m,
        cluster_N=config.cluster_n,
    )


def weight_grad(dq: torch.Tensor, x: torch.Tensor, dw: torch.Tensor, add: bool) -> None:
    # Large dW uses the transposed problem and B300 dynamic persistent scheduler.
    # SM90 uses static scheduling; its dynamic scheduler needs a semaphore.
    large = min(map(round8, dw.shape)) >= 256
    epilogue = accumulate_dw_epilogue if add else identity_epi
    config, _ = select_gemm("dw", x.shape[0], x.shape[1], dq.shape[1], x.device.index)
    epilogue.gemm(
        dq.mT,
        x,
        dw,
        dw if add else None,
        epi_args={},
        b_kn=True,
        is_dynamic_persistent=large and torch.cuda.get_device_capability(x.device)[0] >= 10,
        swap_ab=large,
        tile_M=config.tile_m,
        tile_N=config.tile_n,
        cluster_M=config.cluster_m,
        cluster_N=config.cluster_n,
    )


class RLHeadFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w: torch.Tensor,
        labels: torch.Tensor,
        temperature: float,
        mode: str,
        backward_seq_chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        num_tokens = x.shape[0]
        vocab_size = w.shape[0]
        log_prob = torch.empty(num_tokens, device=x.device, dtype=torch.float32)
        lse = torch.empty_like(log_prob)
        entropy = torch.empty_like(log_prob) if mode != "none" else None
        num_vocab_tiles = (vocab_size + VOCAB_TILE_N - 1) // VOCAB_TILE_N
        target_logit = torch.empty_like(log_prob)
        tile_max_raw, sum_exp = [
            torch.empty((num_tokens, num_vocab_tiles), device=x.device, dtype=torch.float32) for _ in range(2)
        ]
        centered_moment = torch.empty_like(tile_max_raw) if entropy is not None else None
        # Store tile statistics and target logits, without materializing [N, V].
        project_stats(
            x,
            w,
            chunk_vector(labels, 0, num_tokens),
            tile_max_raw,
            sum_exp,
            centered_moment,
            target_logit,
            temperature,
            vocab_size,
        )
        finalize_stats(
            tile_max_raw,
            sum_exp,
            centered_moment,
            target_logit,
            log_prob,
            lse,
            entropy,
            1.0 / temperature,
        )

        # Recompute uses the inputs and per-token statistics; metric entropy
        # contributes no gradient and is not retained in the autograd context.
        ctx.save_for_backward(x, w, labels, lse, entropy if mode == "loss" else None)
        ctx.temperature, ctx.backward_seq_chunk_size = temperature, backward_seq_chunk_size
        ctx.set_materialize_grads(False)
        if mode == "metric":
            ctx.mark_non_differentiable(entropy)
        return log_prob, entropy

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any, grad_lp: torch.Tensor | None, grad_h: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None, None]:
        if grad_lp is None and grad_h is None:
            return (None,) * 6
        saved_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None] = (
            ctx.saved_tensors
        )
        x, w, labels, lse, entropy = saved_tensors
        num_tokens, vocab_size = x.shape[0], w.shape[0]
        if grad_h is None:
            entropy = None
        if grad_lp is None:
            # Entropy-only backward has zero upstream for log_prob.
            grad_lp = torch.zeros_like(lse)
        # One chunk writes BF16 directly; multiple chunks share an FP32 sum.
        dw_dtype = w.dtype if num_tokens <= ctx.backward_seq_chunk_size else torch.float32
        dx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
        dw = torch.empty_like(w, dtype=dw_dtype) if ctx.needs_input_grad[1] else None
        # Reuse one dQ buffer across chunks. Pad its physical row stride to
        # 16 bytes for TMA, while preserving the logical vocabulary dimension.
        dq = torch.empty(
            (min(num_tokens, ctx.backward_seq_chunk_size), round8(vocab_size)), device=x.device, dtype=x.dtype
        )[:, :vocab_size]

        for start in range(0, num_tokens, ctx.backward_seq_chunk_size):
            stop = min(start + ctx.backward_seq_chunk_size, num_tokens)
            x_chunk = x[start:stop]
            dq_chunk = dq[: stop - start]
            recompute_logit_grad(
                x_chunk,
                w,
                chunk_vector(labels, start, stop),
                chunk_vector(lse, start, stop),
                chunk_vector(entropy, start, stop),
                chunk_vector(grad_lp, start, stop),
                chunk_vector(grad_h, start, stop),
                dq_chunk,
                ctx.temperature,
                vocab_size,
            )
            if dx is not None:
                input_grad(dq_chunk, w, dx[start:stop])
            if dw is not None:
                weight_grad(dq_chunk, x_chunk, dw, add=start != 0)

        # Drop dQ before allocating the BF16 dW result. For one chunk, .to is a no-op.
        del dq, dq_chunk
        return dx, dw.to(w.dtype) if dw is not None else None, None, None, None, None


def head(
    x: torch.Tensor,
    w: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    mode: Literal["none", "metric", "loss"],
    backward_seq_chunk_size: int = DEFAULT_BACKWARD_SEQ_CHUNK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return per-token log probability and optional entropy; see the module contract."""
    assert mode in ("none", "metric", "loss")
    if (
        not isinstance(backward_seq_chunk_size, int)
        or backward_seq_chunk_size <= 0
        or backward_seq_chunk_size % 8
    ):
        raise ValueError("backward_seq_chunk_size must be a positive multiple of 8")
    assert isinstance(temperature, (int, float)) and math.isfinite(temperature) and temperature > 0
    assert x.ndim == w.ndim == 2 and labels.ndim == 1
    assert x.shape[1] == w.shape[1] and labels.shape[0] == x.shape[0]
    if x.shape[1] % 8:
        raise ValueError("D (hidden size) must be a multiple of 8")
    assert min(*x.shape, w.shape[0]) > 0
    assert x.is_cuda and x.device == w.device == labels.device
    assert x.dtype == w.dtype == torch.bfloat16 and labels.dtype == torch.int64
    assert x.is_contiguous() and w.is_contiguous() and labels.is_contiguous()
    if w.shape[0] > 2**24:
        raise ValueError("vocab size must be <= 2**24 for exact epilogue coordinates")
    torch._assert_async(
        ((labels >= 0) & (labels < w.shape[0])).all(),
        f"labels must be in [0, {w.shape[0]}); ignore_index is not supported",
    )
    return RLHeadFunction.apply(x, w, labels, float(temperature), mode, backward_seq_chunk_size)
