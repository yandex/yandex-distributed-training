# mypy: disable-error-code="misc,no-untyped-def"

"""Device preparation for Sonic expert parallelism."""

import triton
import triton.language as tl


@triton.jit
def _pack_route_payload_kernel(
    expert_indices,
    scores,
    payload_indices,
    payload_scores,
    indices_stride_m: tl.constexpr,
    scores_stride_m: tl.constexpr,
    num_tokens: tl.constexpr,
    top_k: tl.constexpr,
    block_m: tl.constexpr,
    block_k: tl.constexpr,
):
    rows = tl.program_id(0) * block_m + tl.arange(0, block_m)
    cols = tl.arange(0, block_k)
    mask = (rows[:, None] < num_tokens) & (cols[None, :] < top_k)
    offsets = rows[:, None] * top_k + cols[None, :]
    indices = tl.load(expert_indices + offsets, mask=mask, other=0)
    route_scores = tl.load(scores + offsets, mask=mask, other=0.0)
    tl.store(
        payload_indices + rows[:, None] * indices_stride_m + cols[None, :],
        indices,
        mask=mask,
    )
    tl.store(
        payload_scores + rows[:, None] * scores_stride_m + cols[None, :],
        route_scores,
        mask=mask,
    )


@triton.jit
def _gather_padded_sfa_rowmajor_kernel(
    source_scale,
    padded_gather_idx,
    out,
    source_rows,
    total_padded,
    scale_cols: tl.constexpr,
    block_cols: tl.constexpr,
    block_m: tl.constexpr,
):
    rows = tl.program_id(0) * block_m + tl.arange(0, block_m)
    cols = tl.arange(0, block_cols)
    row_mask = rows < total_padded
    token = tl.load(padded_gather_idx + rows, mask=row_mask, other=source_rows)
    valid = row_mask & (token >= 0) & (token < source_rows)
    values = tl.load(
        source_scale + token[:, None] * scale_cols + cols[None, :],
        mask=valid[:, None] & (cols[None, :] < scale_cols),
        other=1.0,
    )
    tl.store(
        out + rows[:, None] + cols[None, :] * total_padded,
        values,
        mask=row_mask[:, None] & (cols[None, :] < scale_cols),
    )
