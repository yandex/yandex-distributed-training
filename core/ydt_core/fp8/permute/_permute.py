# mypy: disable-error-code="no-untyped-call,no-untyped-def"
import warnings

import torch

from ydt_core.fp8.tensor import FP8BlockwiseTensor

from ._default_repeat_interleave import repeat_interleave_with_default
from ._kernels import grad_scores, repermute

torch._dynamo.config.reorderable_logging_functions.add(warnings.warn)


@torch.compile(fullgraph=False)
def aligned_permute(
    x: FP8BlockwiseTensor,
    top_k_expert_indices: torch.Tensor,
    num_tokens_per_expert: torch.Tensor,
    align: int,
    num_out_tokens: int | None = None,
    aligned_num_tokens_per_expert: torch.Tensor | None = None,
    top_k_expert_scores: torch.Tensor | None = None,
) -> tuple[FP8BlockwiseTensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Dispatch FP8 tokens into expert-major order with alignment padding.

    Args:
        x: Input token matrix as ``FP8BlockwiseTensor`` with shape ``(T, H)``.
        top_k_expert_indices: Expert ids per token with shape ``(T, K)``.
        num_tokens_per_expert: Real routed token counts per expert, shape ``(E,)``.
        align: Per-expert output length alignment (for kernel-friendly layout).
        num_out_tokens: Optional cap on output routed tokens after permutation.
        aligned_num_tokens_per_expert: Optional explicit aligned counts per expert.
        top_k_expert_scores: Optional scores for the top k experts per token.

    Returns:
        A tuple ``(permuted_x, inverse_offsets)`` where:
        - ``permuted_x`` is expert-grouped (and potentially padded/truncated).
        - ``inverse_offsets`` maps each original ``(token, topk)`` to its
          position in the routed sequence and is consumed by
          ``aligned_unpermute``.
        - ``moe_indices`` is the expert indices for the MOE layer
        - ``scores`` is the scores for the MOE layer. It is ``None`` if ``top_k_expert_scores`` is ``None``.
    """
    permuted_x, inverse_offsets, _sorted_indices = AlignedPermuteOp.apply(
        x,
        top_k_expert_indices,
        num_tokens_per_expert,
        align,
        num_out_tokens,
        aligned_num_tokens_per_expert,
    )

    assert isinstance(permuted_x, FP8BlockwiseTensor)
    assert isinstance(inverse_offsets, torch.Tensor)
    assert isinstance(_sorted_indices, torch.Tensor)

    moe_indices, scores = _permute_indices_and_scores(
        sorted_indices=_sorted_indices,
        top_k_expert_indices=top_k_expert_indices,
        num_tokens_per_expert=num_tokens_per_expert,
        align=align,
        top_k_expert_scores=top_k_expert_scores,
    )

    assert moe_indices.shape[0] == permuted_x.shape[0]
    if scores is not None:
        assert scores.shape[0] == permuted_x.shape[0]

    return permuted_x, inverse_offsets, moe_indices, scores


def aligned_unpermute(
    permuted_x: torch.Tensor,
    inverse_offsets: torch.Tensor,
    probs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Undo `aligned_permute` by gathering routed rows back to token order.

    ``inverse_offsets`` is the mapping returned by ``aligned_permute``. When
    ``probs`` is provided (shape ``(T, K)``), routed rows are combined as a
    weighted sum per token; otherwise they are summed equally.
    """
    return AlignedUnpermute.apply(permuted_x, inverse_offsets, probs)  # type: ignore[no-any-return]


class AlignedPermuteOp(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: FP8BlockwiseTensor,
        top_k_expert_indices: torch.Tensor,
        num_tokens_per_expert: torch.Tensor,
        align: int,
        num_out_tokens: int | None = None,
        aligned_num_tokens_per_expert: torch.Tensor | None = None,
    ) -> tuple[FP8BlockwiseTensor, torch.Tensor, torch.Tensor]:
        (data, scale), inverse_offsets, _sorted_indices = _aligned_permute_forward(
            x=x._data,
            top_k_expert_indices=top_k_expert_indices,
            num_tokens_per_expert=num_tokens_per_expert,
            align=align,
            scale=x._scale,
            num_out_tokens=num_out_tokens,
            aligned_num_tokens_per_expert=aligned_num_tokens_per_expert,
        )

        assert scale is not None

        result = FP8BlockwiseTensor(
            data=data,
            scale=scale,
            quant_block_size=x._quant_block_size,
            grad_dtype=x._grad_dtype,
        )

        ctx.save_for_backward(inverse_offsets)
        ctx.mark_non_differentiable(inverse_offsets)
        ctx.set_materialize_grads(False)

        return result, inverse_offsets, _sorted_indices

    @staticmethod
    def backward(
        ctx,
        grad_output: torch.Tensor,
        _inverse_offsets_grad: None,
        _sorted_indices_grad: None,
    ):
        assert _inverse_offsets_grad is None
        assert _sorted_indices_grad is None
        assert grad_output.dtype in {torch.bfloat16, torch.float16, torch.float32}, (
            f"{grad_output.dtype=}"
        )
        (inverse_offsets,) = ctx.saved_tensors

        if not grad_output.is_contiguous():
            warnings.warn(
                "grad_output is not contiguous, so we are calling .contiguous() that may cause performance degradation",
                stacklevel=2,
            )

        grad_output = grad_output.contiguous()

        grad_x = aligned_unpermute(grad_output, inverse_offsets)
        return grad_x, None, None, None, None, None


class AlignedUnpermute(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        permuted_x: torch.Tensor,
        inverse_offsets: torch.Tensor,
        probs: torch.Tensor | None,
    ) -> torch.Tensor:
        ctx.num_permuted_tokens = permuted_x.shape[0]
        if probs is not None:
            ctx.save_for_backward(permuted_x, inverse_offsets, probs)
        else:
            ctx.save_for_backward(inverse_offsets)
        ctx.has_probs = probs is not None

        num_tokens = inverse_offsets.shape[0]

        assert permuted_x.is_contiguous()
        assert permuted_x.is_cuda and inverse_offsets.is_cuda
        assert permuted_x.dim() == 2  # noqa: PLR2004
        assert inverse_offsets.dim() == 2  # noqa: PLR2004

        hidden_dim = permuted_x.shape[1]

        out = permuted_x.new_empty((num_tokens, hidden_dim), dtype=permuted_x.dtype)
        torch.ops.ydt.fp8.unpermute(
            permuted_x=permuted_x,
            inverse_offsets=inverse_offsets,
            probs=probs,
            out=out,
        )
        return out

    @staticmethod
    def backward(
        ctx, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, None, torch.Tensor | None]:
        if ctx.has_probs:
            permuted_x, inverse_offsets, probs = ctx.saved_tensors
        else:
            (inverse_offsets,) = ctx.saved_tensors
            probs = None

        hidden_dim = grad_output.shape[1]
        num_permuted_tokens = ctx.num_permuted_tokens

        if not grad_output.is_contiguous():
            warnings.warn(
                "grad_output is not contiguous, so we are calling .contiguous() that may cause performance degradation",
                stacklevel=2,
            )

        grad_output = grad_output.contiguous()

        grad_permuted_x = grad_output.new_zeros(
            num_permuted_tokens, hidden_dim
        )  # FIXME
        repermute(
            x=grad_output,
            inverse_offsets=inverse_offsets,
            probs=probs,
            out=grad_permuted_x,
            num_permuted_tokens=num_permuted_tokens,
        )

        grad_probs = None
        if probs is not None and ctx.needs_input_grad[2]:
            warnings.warn(
                "Calling unpermute backward with probs consumes much more memory",
                stacklevel=2,
            )

            grad_probs = torch.empty_like(probs)
            grad_scores(
                permuted_x=permuted_x,
                grad_output=grad_output,
                inverse_offsets=inverse_offsets,
                grad_probs=grad_probs,
                num_permuted_tokens=num_permuted_tokens,
            )

        return grad_permuted_x, None, grad_probs


@torch.compile(fullgraph=True)
def _aligned_permute_forward(
    x: torch.Tensor,
    top_k_expert_indices: torch.Tensor,
    num_tokens_per_expert: torch.Tensor,
    align: int,
    scale: torch.Tensor | None = None,
    num_out_tokens: int | None = None,
    aligned_num_tokens_per_expert: torch.Tensor | None = None,
) -> tuple[tuple[torch.Tensor, torch.Tensor | None], torch.Tensor, torch.Tensor]:
    assert x.shape[0] == top_k_expert_indices.shape[0]

    if aligned_num_tokens_per_expert is not None:
        assert num_tokens_per_expert.shape[0] == aligned_num_tokens_per_expert.shape[0]

    num_experts = num_tokens_per_expert.shape[0]

    if num_out_tokens is not None:
        num_out_tokens += num_experts * (align - 1)

    topk = top_k_expert_indices.shape[1]

    if aligned_num_tokens_per_expert is None:
        aligned_num_tokens_per_expert = (
            (num_tokens_per_expert + align - 1) // align
        ) * align

    tail = aligned_num_tokens_per_expert - num_tokens_per_expert

    tail_sum = align * num_experts

    tail_padded_sum = (tail_sum + topk - 1) // topk

    reminder = tail_padded_sum * topk - tail_sum

    top_tail_experts = repeat_interleave_with_default(
        input=torch.arange(0, num_experts, device=x.device),
        repeats=tail,
        default=num_experts,
        output_size=tail_padded_sum * topk,
    )

    top_tail_experts = top_tail_experts.reshape(tail_padded_sum, topk)

    top_k_expert_indices = torch.cat([top_k_expert_indices, top_tail_experts], dim=0)

    sorted_indices = top_k_expert_indices.view(-1).argsort(stable=True)

    inverse_offsets = torch.empty_like(sorted_indices, dtype=torch.int64)
    inverse_offsets[sorted_indices] = torch.arange(
        0, sorted_indices.shape[0], device=sorted_indices.device
    )
    inverse_offsets = inverse_offsets[: x.shape[0] * topk].view(x.shape[0], topk)
    sorted_indices = sorted_indices[: sorted_indices.shape[0] - reminder]

    if num_out_tokens is not None:
        sorted_indices = sorted_indices[:num_out_tokens]

    sorted_indices_per_token = sorted_indices // topk

    padded_x = torch.cat([x, x.new_zeros((tail_padded_sum, x.shape[-1]))], dim=0)
    padded_x = padded_x[sorted_indices_per_token]

    padded_scale = None
    if scale is not None:
        assert x.shape[0] == scale.shape[0]

        padded_scale = torch.cat(
            [scale, scale.new_zeros((tail_padded_sum, scale.shape[-1]))], dim=0
        )
        padded_scale = padded_scale[sorted_indices_per_token]

    return (padded_x, padded_scale), inverse_offsets, sorted_indices


@torch.compile(fullgraph=True)
def _permute_indices_and_scores(
    sorted_indices: torch.Tensor,
    top_k_expert_indices: torch.Tensor,
    num_tokens_per_expert: torch.Tensor,
    align: int,
    top_k_expert_scores: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    device = sorted_indices.device
    topk = top_k_expert_indices.shape[1]
    num_experts = num_tokens_per_expert.shape[0]

    tail_sum = align * num_experts
    tail_padded_sum = (tail_sum + topk - 1) // topk

    moe_tail_indices = torch.full(
        (tail_padded_sum * topk,),
        num_experts,
        device=device,
        dtype=torch.int32,
    ).reshape(tail_padded_sum, topk)
    moe_indices = torch.cat([top_k_expert_indices, moe_tail_indices], dim=0)

    moe_indices = moe_indices.view(-1)[sorted_indices]
    moe_indices = torch.where(moe_indices == num_experts, -1, moe_indices)

    scores = None
    if top_k_expert_scores is not None:
        tail_scores = torch.full(
            (tail_padded_sum * topk,),
            0,
            device=device,
            dtype=top_k_expert_scores.dtype,
        ).reshape(tail_padded_sum, topk)

        scores = torch.cat([top_k_expert_scores, tail_scores], dim=0)

        scores = scores.view(-1)[sorted_indices]

    return moe_indices, scores
