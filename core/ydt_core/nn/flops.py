"""Logical matrix/vector contraction estimates for recursive batch FLOP methods.

Each product counts two FLOPs per multiply-accumulate, including vector shapes
lowered to scalar reductions. Pointwise operations, normalization/softmax
reductions, biases, indexing and memory traffic are excluded. Physical MMA
dispatch, tile shapes and kernel-specific precision need later recipes;
native scalar vector contractions use the BF16/FP16 reference bucket.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Literal

_DELTA_CHUNK_SIZE = 64
_DELTA_SOLVE_BLOCK_SIZE = 16


def gemm(m: int, n: int, k: int, *, batches: int = 1) -> int:
    """Count the reduction in A[...,M,K] @ B[...,K,N].

    Each of batches*M*N output entries reduces K products; counting a
    multiply and add as two FLOPs gives 2*batches*M*N*K. This logical MAC
    convention also counts the first accumulation as an add. It does not
    infer dtype dispatch or padded hardware MMA tile dimensions.
    """
    return 2 * batches * m * n * k


def grouped_gemm(total_rows: int, n: int, k: int) -> int:
    """Sum independent equal-width expert projections.

    Expert e multiplies A_e[M_e,K] by W_e[K,N], costing 2*M_e*N*K.
    Since N and K are shared, summing gives 2*total_rows*N*K, where
    total_rows=sum(M_e). For top-k routing total_rows=tokens*top_k;
    there is no additional multiplication by the number of experts.
    Capacity drops, alignment padding and unequal widths need another recipe.
    """
    return gemm(total_rows, n, k)


type ComputeDtype = Literal["float8_e4m3fn", "float16", "bfloat16", "float32"]


@dataclass(frozen=True)
class PrecisionFlops:
    """FP8 and BF16/FP16/TF32 contraction estimates.

    Treat FP32 GEMMs as TF32 and use the BF16 bucket for their logical FLOPs.
    """

    fp8: int | float = 0
    bf16: int | float = 0

    @property
    def total(self) -> int | float:
        return self.fp8 + self.bf16

    def __add__(self, other: "PrecisionFlops") -> "PrecisionFlops":
        return PrecisionFlops(self.fp8 + other.fp8, self.bf16 + other.bf16)

    def __mul__(self, scale: int | float) -> "PrecisionFlops":
        return PrecisionFlops(self.fp8 * scale, self.bf16 * scale)

    def __truediv__(self, divisor: int) -> "PrecisionFlops":
        return self * (1 / divisor)

    @classmethod
    def at_dtype(cls, count: int, dtype: ComputeDtype) -> "PrecisionFlops":
        if dtype == "float8_e4m3fn":
            return cls(fp8=count)
        if dtype in ("float16", "bfloat16", "float32"):
            # HFU treats FP32 GEMMs as TF32 and uses the BF16 reference peak
            return cls(bf16=count)
        raise ValueError(f"Unsupported matrix dtype: {dtype}")


ZERO_PRECISION_FLOPS = PrecisionFlops()


@dataclass(frozen=True)
class FlopPrecision:
    """Fixed compute policy for one recursive analytical traversal."""

    dtype: ComputeDtype = "bfloat16"
    fp8: bool = False
    autocast: bool = False
    weight_grad_dtype: ComputeDtype | None = None
    context_parallel_size: int = 1
    gqsa_cp_impl: Literal["a2a", "ulysses"] = "a2a"
    data_parallel_size: int = 1

    def for_experts(self) -> "FlopPrecision":
        if not self.fp8:
            return self
        return replace(self, dtype="float8_e4m3fn", weight_grad_dtype="bfloat16")

    def for_router(self, router_dtype: Literal["float32"] | None) -> "FlopPrecision":
        if router_dtype is None or self.autocast:
            return self
        return replace(self, dtype=router_dtype)

    def without_fp8(self) -> "FlopPrecision":
        return replace(self, fp8=False)


DEFAULT_PRECISION = FlopPrecision()


@dataclass(frozen=True)
class FlopCount:
    """Canonical model work and execution work, including recomputation.

    Model work uses the BF16 reference peak. None marks an unavailable execution
    component: HFU is then unavailable, while canonical MFU remains usable.
    """

    model: PrecisionFlops = ZERO_PRECISION_FLOPS
    forward: PrecisionFlops | None = ZERO_PRECISION_FLOPS
    backward: PrecisionFlops | None = ZERO_PRECISION_FLOPS
    recompute: PrecisionFlops | None = ZERO_PRECISION_FLOPS

    @property
    def model_total(self) -> int | float:
        return self.model.total

    @property
    def execution(self) -> PrecisionFlops | None:
        if self.forward is None or self.backward is None:
            return None
        return self.forward + self.backward

    @property
    def by_precision(self) -> PrecisionFlops | None:
        execution = self.execution
        if execution is None or self.recompute is None:
            return None
        return execution + self.recompute

    @property
    def total(self) -> int | float | None:
        counts = self.by_precision
        return counts.total if counts is not None else None

    @classmethod
    def at_precision(
        cls,
        forward: int,
        backward: int,
        precision: FlopPrecision,
        *,
        model_flops: int | None = None,
    ) -> "FlopCount":
        return cls(
            model=PrecisionFlops(
                bf16=forward + backward if model_flops is None else model_flops
            ),
            forward=PrecisionFlops.at_dtype(forward, precision.dtype),
            backward=PrecisionFlops.at_dtype(backward, precision.dtype),
        )

    def forward_count(self) -> "FlopCount":
        """Select hardware replay without adding canonical model work."""
        return FlopCount(forward=self.forward)

    def __add__(self, other: "FlopCount") -> "FlopCount":
        return FlopCount(
            model=self.model + other.model,
            forward=self.forward + other.forward
            if self.forward is not None and other.forward is not None
            else None,
            backward=self.backward + other.backward
            if self.backward is not None and other.backward is not None
            else None,
            recompute=self.recompute + other.recompute
            if self.recompute is not None and other.recompute is not None
            else None,
        )

    def __sub__(self, other: "FlopCount") -> "FlopCount":
        return self + other * -1

    def __radd__(self, other: int) -> "FlopCount":
        if other != 0:
            raise TypeError("Add directional FLOP counts, or zero when summing")
        return self

    def __mul__(self, scale: int | float) -> "FlopCount":
        return FlopCount(
            model=self.model * scale,
            forward=self.forward * scale if self.forward is not None else None,
            backward=self.backward * scale if self.backward is not None else None,
            recompute=self.recompute * scale if self.recompute is not None else None,
        )

    def __rmul__(self, scale: int | float) -> "FlopCount":
        return self * scale

    def __truediv__(self, divisor: int) -> "FlopCount":
        return self * (1 / divisor)


@dataclass(frozen=True)
class FlopWorkload:
    sequence_lengths: Sequence[int]

    def __post_init__(self) -> None:
        object.__setattr__(self, "sequence_lengths", tuple(self.sequence_lengths))

    @property
    def num_tokens(self) -> int:
        return sum(self.sequence_lengths)

    def attention_pairs(self, *, causal: bool) -> int:
        """Sum L*(L+1)/2 for causal attention, L*L otherwise. For specific attention masks calculate inplace."""
        return sum(
            length * (length + 1) // 2 if causal else length * length
            for length in self.sequence_lengths
        )


@lru_cache(maxsize=512)
def linear(
    rows: int,
    in_features: int,
    out_features: int,
    *,
    input_grad: bool = True,
    weight_grad: bool = True,
    precision: FlopPrecision = DEFAULT_PRECISION,
) -> FlopCount:
    """Count Y=X[M,K]@W[K,J] and each requested adjoint GEMM.

    Forward computes M*J dot products of length K: 2*M*K*J FLOPs.
    dX=dY[M,J]@W.T[J,K] and dW=X.T[K,M]@dY[M,J] each have the
    same MAC count. A trainable layer therefore has three products, or
    6*M*K*J; input_grad/weight_grad omit the corresponding adjoints.
    """
    return _linear_products(
        gemm(rows, out_features, in_features), input_grad, weight_grad, precision
    )


def grouped_linear(
    total_rows: int,
    in_features: int,
    out_features: int,
    *,
    precision: FlopPrecision = DEFAULT_PRECISION,
) -> FlopCount:
    return _linear_products(
        grouped_gemm(total_rows, out_features, in_features), True, True, precision
    )


def _linear_products(
    products: int,
    input_grad: bool,
    weight_grad: bool,
    precision: FlopPrecision,
) -> FlopCount:
    forward = PrecisionFlops.at_dtype(products, precision.dtype)
    backward = PrecisionFlops()
    if input_grad:
        backward += forward
    if weight_grad:
        backward += PrecisionFlops.at_dtype(
            products,
            precision.weight_grad_dtype or precision.dtype,
        )
    return FlopCount(
        model=PrecisionFlops(bf16=products * (1 + int(input_grad) + int(weight_grad))),
        forward=forward,
        backward=backward,
    )


@lru_cache(maxsize=32)
def attention_products(
    workload: FlopWorkload,
    query_heads: int,
    kv_heads: int,
    head_dim: int,
    *,
    causal: bool,
    sliding_window: int | None = None,
    value_dim: int | None = None,
    precision: FlopPrecision = DEFAULT_PRECISION,
) -> FlopCount:
    """QK.T/PV cost 2*H*A*(dq+dv); four adjoints cost twice that.

    A counts visible pairs per document, including the causal diagonal.
    The execution estimate includes one backward QK.T replay (2*H*A*dq).
    KV sharing changes projection widths, not the number of query-head scores.
    """
    if query_heads % kv_heads:
        raise ValueError("query_heads must be divisible by kv_heads")
    value_dim = head_dim if value_dim is None else value_dim
    pairs = workload.attention_pairs(causal=causal)
    if causal and sliding_window is not None:
        # A window of width W removes a triangle of side L-W from each longer document.
        pairs -= sum(
            (length - sliding_window) * (length - sliding_window + 1) // 2
            for length in workload.sequence_lengths
            if length > sliding_window
        )
    qk = gemm(pairs, head_dim, 1, batches=query_heads)
    pv = gemm(pairs, value_dim, 1, batches=query_heads)
    return FlopCount.at_precision(
        qk + pv,
        3 * qk + 2 * pv,
        precision,
        model_flops=3 * (qk + pv),
    )


def completed_block_pairs(length: int, ratio: int) -> int:
    blocks, tail = divmod(length, ratio)
    return ratio * blocks * (blocks - 1) // 2 + blocks * (tail + 1)


@lru_cache(maxsize=32)
def gqsa_attention_pairs(workload: FlopWorkload, ratio: int, top_k: int) -> int:
    """Count selected complete blocks plus the unfinished causal block per query."""
    pairs = 0
    for length in workload.sequence_lengths:
        blocks, tail = divmod(length, ratio)
        selected = (
            completed_block_pairs(length, ratio)
            if blocks <= top_k
            else ratio * top_k * (top_k - 1) // 2 + top_k * (length - ratio * top_k + 1)
        )
        partial = blocks * ratio * (ratio - 1) // 2
        partial += tail * (tail + 1) // 2
        pairs += ratio * selected + partial
    return pairs


@lru_cache(maxsize=512)
def _delta_chunk(
    rows: int,
    key_dim: int,
    value_dim: int,
    kind: Literal["gdn", "kda", "gdn2"],
    safe_gate: bool,
    precision: FlopPrecision,
) -> FlopCount:
    """Count one value head's FLA chunk graph, with logical width m=rows.

    Write U=2*m*K*V, QK=2*m^2*K, PV=2*m^2*V and I=2*m^3, where
    K=key_dim and V=value_dim. U is one state-size GEMM, QK/PV are
    one full chunk-square GEMM with key/value contraction dimension,
    and I is one inverse-adjoint GEMM. Three U products in forward are
    the W@state prediction, K.T@new_values state update and Q@state
    output. Backward uses eight U: two state-reconstruction products,
    three products propagating dstate/dvalues and three producing dQ/dK/dW.

    For 16-token inverse blocks r_i=min(16,max(0,m-16*i)), let
    O=sum_{i>j}r_i*r_j, D=sum_i r_i^2 and G(A)=2*A*K. GDN forms KK.T
    on lower blocks including full diagonal blocks, costing G(O+D).
    KDA/GDN2 form both QK.T and KK.T, costing 2*G(E), where
    E=O+safe_gate*D; unsafe diagonal scores are scalar reductions.
    Inverse block (i,j) uses one left product and i-j inner products, so
    merging costs M=2*sum_{i>j}(r_i*r_j*sum_{k=j..i}r_k). These TF32 GEMMs
    use the BF16 bucket without throughput weighting; scalar diagonal solves
    are excluded. A full 64-token chunk has 16 such 16x16 GEMMs.

    GDN forward is 3*U+2*QK+2*PV+G(O+D)+M: the extra QK/PV pairs
    are WY transforms A@K/A@V and local Q@K.T / scores@new_values.
    Its backward is 8*U+9*QK+5*PV+2*I. The nine QK products are one
    WY replay, one local-score replay, two local-score adjoints, two WY
    key adjoints, one KK.T replay and two KK.T adjoints. The five PV
    products are one WY replay, two local-output adjoints and two WY
    value adjoints. The two I products differentiate the inverse.

    KDA/GDN2 save their score matrices: forward is
    3*U+QK+2*PV+2*G(E)+M; backward is
    8*U+3*QK+5*PV+2*I+4*G(E). The three QK products are WY replay
    and its two key adjoints; four G(E) products differentiate the two
    saved score matrices. State/value/inverse products are as above.
    """
    blocks = [
        min(_DELTA_SOLVE_BLOCK_SIZE, rows - start)
        for start in range(0, rows, _DELTA_SOLVE_BLOCK_SIZE)
    ]
    diagonal = sum(width * width for width in blocks)
    off_diagonal = sum(
        width * previous for i, width in enumerate(blocks) for previous in blocks[:i]
    )
    inverse_merge = sum(
        gemm(width, previous, sum(blocks[j : i + 1]))
        for i, width in enumerate(blocks)
        for j, previous in enumerate(blocks[:i])
    )
    state = gemm(rows, value_dim, key_dim)
    key_products = gemm(rows, rows, key_dim)
    value_products = gemm(rows, rows, value_dim)
    inverse_adjoint = 2 * gemm(rows, rows, rows)
    if kind == "gdn":
        return FlopCount.at_precision(
            3 * state
            + 2 * (key_products + value_products)
            + gemm(off_diagonal + diagonal, key_dim, 1)
            + inverse_merge,
            8 * state + 9 * key_products + 5 * value_products + inverse_adjoint,
            precision,
            model_flops=0,
        )
    score_area = off_diagonal + (diagonal if safe_gate else 0)
    return FlopCount.at_precision(
        3 * state
        + key_products
        + 2 * value_products
        + 2 * gemm(score_area, key_dim, 1)
        + inverse_merge,
        8 * state
        + 3 * key_products
        + 5 * value_products
        + inverse_adjoint
        + 4 * gemm(score_area, key_dim, 1),
        precision,
        model_flops=0,
    )


@lru_cache(maxsize=32)
def chunk_delta_rule(
    workload: FlopWorkload,
    heads: int,
    key_dim: int,
    value_dim: int,
    *,
    kind: Literal["gdn", "kda", "gdn2"],
    safe_gate: bool = False,
    precision: FlopPrecision = DEFAULT_PRECISION,
) -> FlopCount:
    """Sum the chunk-64 training GEMMs over documents and value heads.

    Each length L contributes floor(L/64) chunks of width 64 and one
    nonempty tail of width L%64. _delta_chunk counts the WY construction,
    state propagation, local output and backward reconstruction for each
    width; multiplying by heads accounts for each value head's state.
    Chunks do not cross document boundaries, and zero initial states do
    not remove the state GEMMs. Projection linears belong to the caller.
    Physical padding, repeated tile products, FlashQLA and CP affine-state
    preprocessing need backend recipes.

    For canonical MFU, a token has three state-size bilinear products
    (prediction, outer-product update, output read) and their six adjoints.
    At 2*K*V per product this gives 18*N*heads*K*V, independent of chunk
    size or backward reconstruction, matching TorchTitan's reference at
    commit 2ffc9fd3f802. This reference does not select a recurrent
    training kernel; the execution estimate uses the chunk graph above.
    """
    if precision.dtype not in ("float16", "bfloat16"):
        raise NotImplementedError(
            "Delta-rule FLOP accounting requires BF16 or FP16 inputs"
        )
    if kind not in ("gdn", "kda", "gdn2"):
        raise ValueError(f"Unsupported delta rule: {kind}")
    chunks: Counter[int] = Counter()
    for length in workload.sequence_lengths:
        full, tail = divmod(length, _DELTA_CHUNK_SIZE)
        chunks[_DELTA_CHUNK_SIZE] += full
        if tail:
            chunks[tail] += 1
    count = heads * sum(
        (
            count * _delta_chunk(rows, key_dim, value_dim, kind, safe_gate, precision)
            for rows, count in chunks.items()
            if count
        ),
        FlopCount(),
    )
    return replace(
        count,
        model=PrecisionFlops(
            bf16=9 * gemm(workload.num_tokens, value_dim, key_dim, batches=heads)
        ),
    )
