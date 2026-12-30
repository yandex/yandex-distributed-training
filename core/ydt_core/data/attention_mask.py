# flake8: noqa: F722
import abc
from collections.abc import Callable
from dataclasses import dataclass

from jaxtyping import Bool, Int
from torch import Tensor

type TorchMaskMod = Callable[
    [Int[Tensor, ""], Int[Tensor, ""], Int[Tensor, ""], Int[Tensor, ""]],
    Bool[Tensor, ""],
]


@dataclass(frozen=True, eq=False, kw_only=True)
class AttentionMask(abc.ABC):
    """Tensor-only state shared across a compatible attention stack.

    All tensor fields must be visible to pipeline and FSDP pytree reconstruction.
    Native backend objects and predicates are reconstructed by the consumer.

    Tables describe one selected backend, with KV lists for the forward pass
    and transposed Q lists for backward. Partial blocks require the elementwise
    predicate; full blocks bypass it. FA4 may use different forward and backward
    tile sizes, so their block counts need not match.
    """

    q_length: int
    kv_length: int
    # Flex and FA4 forward tile geometry; tables are built for one backend.
    block_size: tuple[int, int]
    # Flex and FA4: partially visible KV blocks per query block (forward).
    kv_num_blocks: Int[Tensor, "batch heads q_blocks"] | None = None
    kv_indices: Int[Tensor, "batch heads q_blocks kv_blocks"] | None = None
    # Flex and FA4: fully visible KV blocks, which bypass the elementwise mask.
    full_kv_num_blocks: Int[Tensor, "batch heads q_blocks"] | None = None
    full_kv_indices: Int[Tensor, "batch heads q_blocks kv_blocks"] | None = None
    # Flex: BlockMask Q tables; FA4: separately tiled transposed backward tables.
    # Partially visible query blocks per KV block.
    q_num_blocks: Int[Tensor, "batch heads backward_kv_blocks"] | None = None
    q_indices: (
        Int[Tensor, "batch heads backward_kv_blocks backward_q_blocks"] | None
    ) = None
    # Flex and FA4: fully visible query blocks in the corresponding Q layout.
    full_q_num_blocks: Int[Tensor, "batch heads backward_kv_blocks"] | None = None
    full_q_indices: (
        Int[Tensor, "batch heads backward_kv_blocks backward_q_blocks"] | None
    ) = None
    # FA4 uses this backward tile geometry; Flex uses BlockMask.block_size.
    backward_block_size: tuple[int, int] | None = None
    # FA4 tile geometry depends on the layer head dimension; unused by Flex.
    head_dim: int | None = None

    @abc.abstractmethod
    def build_torch_mask_mod(self) -> TorchMaskMod:
        """Bind a predicate to the current semantic coordinate tensors.

        Flex calls it with scalar tensor indices ``(batch, head, q, kv)`` and
        expects a scalar boolean: True allows attention. Keep the rule traceable
        and vmappable; do not capture native backend state in the dataclass.
        """

    def validate_lengths(self, q_length: int, kv_length: int) -> None:
        """Reject reuse with a different global Q/KV extent, including under CP."""
        if (q_length, kv_length) != (self.q_length, self.kv_length):
            raise ValueError(
                f"Attention mask requires q={self.q_length}, kv={self.kv_length}; "
                f"got q={q_length}, kv={kv_length}."
            )
