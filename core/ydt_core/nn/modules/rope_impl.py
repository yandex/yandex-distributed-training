# flake8: noqa: N803

from abc import ABC, abstractmethod
from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton


class VisionRoPEImplBase(ABC):
    @abstractmethod
    def __call__(
        self,
        xq: torch.Tensor,
        xk: torch.Tensor,
        /,
        *,
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        position_indices: torch.Tensor,
        kv_position_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


class TorchVisionRoPEImpl(VisionRoPEImplBase):
    def __call__(
        self,
        xq: torch.Tensor,
        xk: torch.Tensor,
        /,
        *,
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        position_indices: torch.Tensor,
        kv_position_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos = cos_cache[position_indices].flatten(1).unsqueeze(-2).to(torch.float32)
        sin = sin_cache[position_indices].flatten(1).unsqueeze(-2).to(torch.float32)
        kv_cos = (
            cos_cache[kv_position_indices].flatten(1).unsqueeze(-2).to(torch.float32)
            if kv_position_indices is not None
            else cos
        )
        kv_sin = (
            sin_cache[kv_position_indices].flatten(1).unsqueeze(-2).to(torch.float32)
            if kv_position_indices is not None
            else sin
        )

        # partially based on https://github.com/huggingface/transformers/blob/bbb51c83c151c3285d7f0e63ea6a68165c61cc58/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py#L960
        xq_dtype = xq.dtype
        xk_dtype = xk.dtype

        xq_left, xq_right = xq.to(torch.float32).chunk(2, dim=-1)
        xk_left, xk_right = xk.to(torch.float32).chunk(2, dim=-1)

        xq_out_1, xq_out_2 = (
            xq_left * cos - xq_right * sin,
            xq_right * cos + xq_left * sin,
        )
        xk_out_1, xk_out_2 = (
            xk_left * kv_cos - xk_right * kv_sin,
            xk_right * kv_cos + xk_left * kv_sin,
        )

        xq = torch.cat((xq_out_1, xq_out_2), dim=-1)
        xk = torch.cat((xk_out_1, xk_out_2), dim=-1)

        return xq.to(xq_dtype), xk.to(xk_dtype)


class TritonVisionRoPEImpl(VisionRoPEImplBase):
    def __call__(
        self,
        xq: torch.Tensor,
        xk: torch.Tensor,
        /,
        *,
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        position_indices: torch.Tensor,
        kv_position_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return cast(
            "tuple[torch.Tensor, torch.Tensor]",
            (
                self._fused_forward(xq, position_indices, cos_cache, sin_cache),
                self._fused_forward(
                    xk,
                    position_indices
                    if kv_position_indices is None
                    else kv_position_indices,
                    cos_cache,
                    sin_cache,
                ),
            ),
        )

    @staticmethod
    @triton.jit  # type: ignore[misc]
    def _vision_rope_kernel(  # type: ignore[no-untyped-def]
        X,
        Positions,
        Cos,
        Sin,
        Out,
        n_rows,
        n_positions,
        N_HEADS: tl.constexpr,
        HALF_DIM: tl.constexpr,
        X_TOKEN_STRIDE: tl.constexpr,
        X_HEAD_STRIDE: tl.constexpr,
        X_DIM_STRIDE: tl.constexpr,
        POS_TOKEN_STRIDE: tl.constexpr,
        POS_AXIS_STRIDE: tl.constexpr,
        INVERSE: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_DIM: tl.constexpr,
    ):
        rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        dims = tl.arange(0, BLOCK_DIM)
        mask = (rows[:, None] < n_rows) & (dims[None, :] < HALF_DIM)
        tokens, heads = rows // N_HEADS, rows % N_HEADS
        axis, freq = dims // (HALF_DIM // 2), dims % (HALF_DIM // 2)
        positions = tl.load(
            Positions
            + tokens[:, None] * POS_TOKEN_STRIDE
            + axis[None, :] * POS_AXIS_STRIDE,
            mask=mask,
            other=0,
        )
        positions = tl.where(positions < 0, positions + n_positions, positions)
        offsets = positions * (HALF_DIM // 2) + freq[None, :]
        cos = tl.load(Cos + offsets, mask=mask, other=0).to(tl.float32)
        sin = tl.load(Sin + offsets, mask=mask, other=0).to(tl.float32)
        if INVERSE:
            sin = -sin
        x_offsets = (
            tokens[:, None].to(tl.int64) * X_TOKEN_STRIDE
            + heads[:, None] * X_HEAD_STRIDE
            + dims[None, :] * X_DIM_STRIDE
        )
        left = tl.load(X + x_offsets, mask=mask, other=0).to(tl.float32)
        right = tl.load(X + x_offsets + HALF_DIM * X_DIM_STRIDE, mask=mask, other=0).to(
            tl.float32
        )
        out_offsets = rows[:, None].to(tl.int64) * (2 * HALF_DIM) + dims[None, :]
        tl.store(
            Out + out_offsets,
            left * cos - right * sin,
            mask=mask,
        )
        tl.store(
            Out + out_offsets + HALF_DIM,
            right * cos + left * sin,
            mask=mask,
        )

    @staticmethod
    @triton_op("ydt::vision_rope", mutates_args=())
    def _fused_forward(
        x: torch.Tensor,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        inverse: bool = False,
    ) -> torch.Tensor:
        assert x.ndim == 3 and x.shape[-1] == 4 * cos.shape[1]  # noqa: PLR2004
        assert positions.shape == (x.shape[0], 2)
        assert x.device == positions.device
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        if x.numel() == 0:
            return out
        half_dim = x.shape[-1] // 2
        n_rows = x.shape[0] * x.shape[1]
        wrap_triton(TritonVisionRoPEImpl._vision_rope_kernel)[
            (triton.cdiv(n_rows, 32),)
        ](
            x,
            positions,
            cos,
            sin,
            out,
            n_rows,
            cos.shape[0],
            x.shape[1],
            half_dim,
            *x.stride(),
            *positions.stride(),
            inverse,
            32,
            triton.next_power_of_2(half_dim),
        )
        return out

    @staticmethod
    def _setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        _, positions, cos, sin, ctx.inverse = inputs
        ctx.save_for_backward(positions, cos, sin)

    @staticmethod
    def _fused_backward(
        ctx: Any, grad: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None, None]:
        positions, cos, sin = ctx.saved_tensors
        return (
            TritonVisionRoPEImpl._fused_forward(
                grad, positions, cos, sin, not ctx.inverse
            ),
            None,
            None,
            None,
            None,
        )


TritonVisionRoPEImpl._fused_forward.register_autograd(
    TritonVisionRoPEImpl._fused_backward,
    setup_context=TritonVisionRoPEImpl._setup_context,
)
