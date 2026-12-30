# ruff: noqa: N803
# mypy: disable-error-code="misc,no-untyped-def"
"""Shared routing-metadata kernels for optimized MoE implementations."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def build_sonic_gather_metadata_kernel(
    cu,
    token_ids,
    packed_assignment,
    gather_idx,
    padded_gather_idx,
    sentinel,
    assignments,
    total,
    experts: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active_rows = tl.load(cu + experts)
    mask = (rows < active_rows) & (rows < total)
    expert = tl.zeros((BLOCK,), dtype=tl.int32)
    for e in tl.static_range(1, experts):
        expert += (rows >= tl.load(cu + e)).to(tl.int32)
    assignment = tl.load(packed_assignment + rows, mask=mask, other=-1)
    valid = mask & (assignment >= 0) & (assignment < assignments)
    token = tl.load(token_ids + assignment, mask=valid, other=sentinel)
    token = tl.where(valid, token, sentinel)
    tl.store(gather_idx + rows, token, mask=mask)
    # dQaccum inserts one 128-row scale gap per preceding expert. Our
    # expert-major rows are already 128-aligned, so this offset is exact.
    tl.store(padded_gather_idx + rows + expert * 128, token, mask=mask)


@triton.jit
def build_padded_identity_kernel(
    cu,
    padded_idx,
    total,
    experts: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active_rows = tl.load(cu + experts)
    mask = (rows < active_rows) & (rows < total)
    expert = tl.zeros((BLOCK,), dtype=tl.int32)
    for e in tl.static_range(1, experts):
        expert += (rows >= tl.load(cu + e)).to(tl.int32)
    tl.store(padded_idx + rows + expert * 128, rows, mask=mask)


__all__ = [
    "build_padded_identity_kernel",
    "build_sonic_gather_metadata_kernel",
]
