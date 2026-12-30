# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
# Portions of this code are from DeepSeek DeepEP project
# Copyright (c) 2025 DeepSeek
# Licensed under the MIT License - https://github.com/deepseek-ai/DeepEP/blob/main/LICENSE


from typing import Any, cast

import torch
from deep_ep import HybridEPBuffer  # type: ignore[import-untyped]

_hybrid_ep_buffer: Any | None = None


def init_hybrid_ep_buffer(
    group: torch.distributed.ProcessGroup,
    hidden_dim: int,
    seq_len: int,
    num_local_experts: int,
    num_sms_dispatch_api: int,
    num_sms_combine_api: int,
    fp8_dispatch: bool,
) -> None:
    """Initialize the HybridEP buffer, including buffer allocation and metadata initialization.

    If a runtime dispatch/combine requires a larger buffer than the one
    initialized, the buffer will be reallocated at runtime,
    incuring extra run-time overhead.

    Args:
        group (torch.distributed.ProcessGroup):
            Process group for HybridEP all-to-all communication.
        hidden_dim (int):
            Hidden dimension of the input tensor.
        seq_len (int):
            Maximum sequence length of the input tensor.
        num_local_experts (int):
            Number of local experts.
        num_sms_dispatch_api (int):
            Number of SMs used by the dispatch API.
        num_sms_combine_api (int):
            Number of SMs used by the combine API.
        fp8_dispatch (bool):
            Whether to use FP8 communication during the dispatch phase.
    """
    assert not fp8_dispatch, "HybridEP dispatcher does not support fp8 dispatch now"
    global _hybrid_ep_buffer  # noqa: PLW0603
    _hybrid_ep_buffer = HybridEPBuffer(
        group=group,
        hidden_dim=hidden_dim,
        max_num_of_tokens_per_rank=seq_len,
        num_local_experts=num_local_experts,
        use_fp8=fp8_dispatch,
        num_sms_dispatch_api=num_sms_dispatch_api,
        num_sms_combine_api=num_sms_combine_api,
    )


def reset_hybrid_ep_buffer() -> None:
    """Reset the HybridEP buffer."""
    global _hybrid_ep_buffer  # noqa: PLW0603
    _hybrid_ep_buffer = None


class HybridEPDispatch(torch.autograd.Function):
    """Fused dispatch operation for permute + dispatch a2a + permute using the HybridEP backend."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        routing_map: torch.Tensor,
        probs: torch.Tensor,
        group: torch.distributed.ProcessGroup,
        num_local_experts: int,
        num_permuted_tokens: int,
        num_sms: int = 16,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        Any,
    ]:
        """Forward pass of fused dispatch of the HybridEP backend."""
        if _hybrid_ep_buffer is None:
            seq_len, hidden_dim = x.shape[-2:]
            fp8_dispatch = False  # Currently, we do not support fp8 dispatch
            init_hybrid_ep_buffer(
                group,
                hidden_dim,
                seq_len,
                num_local_experts,
                num_sms,
                num_sms,
                fp8_dispatch,
            )

        assert _hybrid_ep_buffer is not None

        # Process the dispatch
        (
            dispatched_hidden,
            dispatched_probs,
            dispatched_scaling_factor,
            tokens_per_expert,
            handle,
        ) = _hybrid_ep_buffer.dispatch_with_permute(
            hidden=x,
            routing_map=routing_map,
            probs=probs,
            num_of_experts_per_rank=num_local_experts,
            num_permuted_tokens=num_permuted_tokens,
            non_blocking=True,
        )

        ctx.handle = handle
        return (
            dispatched_hidden,
            dispatched_probs,
            dispatched_scaling_factor,
            tokens_per_expert,
            handle,
        )

    @staticmethod
    def backward(
        ctx: Any,
        grad_x: torch.Tensor,
        grad_probs: torch.Tensor,
        grad_scaling_factor: torch.Tensor | None,
        grad_tokens_per_expert: torch.Tensor,
        grad_handle: Any,
    ) -> tuple[torch.Tensor, None, torch.Tensor, None, None, None, None]:
        """Backward pass of fused dispatch of the HybridEP backend."""
        assert _hybrid_ep_buffer is not None
        handle = ctx.handle
        combined_hidden, combined_probs = _hybrid_ep_buffer.combine_with_unpermute(
            hidden=grad_x,
            probs=grad_probs,
            handle=handle,
        )

        return combined_hidden, None, combined_probs, None, None, None, None


class HybridEPCombine(torch.autograd.Function):
    """Fused combine operation for permute + combine a2a + permute using the HybridEP backend."""

    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, handle: Any, num_permuted_tokens: int
    ) -> torch.Tensor:
        """Forward pass of fused combine of the HybridEP backend."""
        assert _hybrid_ep_buffer is not None
        combined_hidden, _ = _hybrid_ep_buffer.combine_with_unpermute(
            hidden=x,
            handle=handle,
        )
        ctx.handle = handle
        ctx.num_permuted_tokens = num_permuted_tokens
        return cast("torch.Tensor", combined_hidden)

    @staticmethod
    def backward(ctx: Any, grad_x: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        """Backward pass of fused combine of the HybridEP backend."""
        assert _hybrid_ep_buffer is not None
        handle = ctx.handle
        dispatched_hidden, _, _, _, _ = _hybrid_ep_buffer.dispatch_with_permute(
            hidden=grad_x,
            handle=handle,
            num_permuted_tokens=ctx.num_permuted_tokens,
            non_blocking=True,
        )
        return dispatched_hidden, None, None


@torch.compiler.disable()  # type: ignore[misc, no-untyped-call]
def hybrid_ep_dispatch(
    x: torch.Tensor,
    routing_map: torch.Tensor,
    probs: torch.Tensor,
    group: torch.distributed.ProcessGroup,
    num_local_experts: int,
    num_permuted_tokens: int,
    num_sms: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, Any]:
    return cast(
        "tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, Any]",
        HybridEPDispatch.apply(  # type: ignore[no-untyped-call]
            x,
            routing_map,
            probs,
            group,
            num_local_experts,
            num_permuted_tokens,
            num_sms,
        ),
    )


@torch.compiler.disable()  # type: ignore[misc, no-untyped-call]
def hybrid_ep_combine(
    x: torch.Tensor, handle: Any, num_permuted_tokens: int
) -> torch.Tensor:
    return cast(
        "torch.Tensor",
        HybridEPCombine.apply(  # type: ignore[no-untyped-call]
            x, handle, num_permuted_tokens
        ),
    )
