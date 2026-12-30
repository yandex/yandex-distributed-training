# flake8: noqa: F722
import abc
from dataclasses import dataclass, replace
from typing import ClassVar

import attrs
import cattrs
import torch
from cattrs.strategies import configure_tagged_union
from jaxtyping import Bool, Int
from torch import Tensor
from torch.export import register_dataclass
from torch.nn.attention.flex_attention import BlockMask, create_block_mask

from ydt_core.data.attention_mask import AttentionMask, TorchMaskMod
from ydt_core.experimental.distributed.pipeline_parallel.common import (
    BUILD_ATTENTION_MASK_TAG,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_cpu_object_factory,
    pp_func_factory,
)

# Eagle requires compiled construction to avoid materializing a dense mask.
# Torch 2.13 coalescing analysis fails on its dynamic scalar mask expressions.
_create_block_mask_compiled = torch.compile(
    create_block_mask, options={"triton.coalesce_tiling_analysis": False}
)


@pp_func_factory(physical_resource="GPU", op_name=BUILD_ATTENTION_MASK_TAG)
def _build_flex_layout(
    mask: AttentionMask,
    *,
    device: torch.device,
    compiled: bool,
) -> tuple[
    Tensor,
    Tensor,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    tuple[int, int],
]:
    create = _create_block_mask_compiled if compiled else create_block_mask
    block_mask = create(
        mask.build_torch_mask_mod(),
        B=None,
        H=None,
        Q_LEN=mask.q_length,
        KV_LEN=mask.kv_length,
        device=device,
        BLOCK_SIZE=mask.block_size,
    )
    return (
        block_mask.kv_num_blocks,
        block_mask.kv_indices,
        block_mask.full_kv_num_blocks,
        block_mask.full_kv_indices,
        block_mask.q_num_blocks,
        block_mask.q_indices,
        block_mask.full_q_num_blocks,
        block_mask.full_q_indices,
        mask.block_size,
    )


def build_flex_attention_mask[MaskT: AttentionMask](
    mask: MaskT,
    *,
    device: torch.device,
    compiled: bool = False,
) -> MaskT:
    """Populate Flex's forward/backward sparse tables, preserving the mask type.

    The input supplies semantic coordinates and tile sizes; the returned copy
    can be shared across compatible layers. ``compiled`` compiles layout
    construction and its predicate, independently of the attention kernel.
    """
    (
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
        q_num_blocks,
        q_indices,
        full_q_num_blocks,
        full_q_indices,
        block_size,
    ) = _build_flex_layout(
        mask,
        device=device,
        compiled=compiled,
    )
    return replace(
        mask,
        kv_num_blocks=kv_num_blocks,
        kv_indices=kv_indices,
        full_kv_num_blocks=full_kv_num_blocks,
        full_kv_indices=full_kv_indices,
        q_num_blocks=q_num_blocks,
        q_indices=q_indices,
        full_q_num_blocks=full_q_num_blocks,
        full_q_indices=full_q_indices,
        block_size=block_size,
        backward_block_size=block_size[::-1],
    )


def as_flex_block_mask(
    mask: AttentionMask, *, q_length: int, kv_length: int
) -> BlockMask:
    """Wrap existing tables without copying tensors or rebuilding the layout.

    Lengths refer to the global packed streams, including when attention uses
    context parallelism. Bind the predicate afresh so reconstructed masks use
    their current coordinate tensors.
    """
    mask.validate_lengths(q_length, kv_length)
    if mask.kv_num_blocks is None or mask.kv_indices is None:
        raise ValueError("Attention mask has no sparse layout.")
    return BlockMask(
        seq_lengths=(q_length, kv_length),
        kv_num_blocks=mask.kv_num_blocks,
        kv_indices=mask.kv_indices,
        full_kv_num_blocks=mask.full_kv_num_blocks,
        full_kv_indices=mask.full_kv_indices,
        q_num_blocks=mask.q_num_blocks,
        q_indices=mask.q_indices,
        full_q_num_blocks=mask.full_q_num_blocks,
        full_q_indices=mask.full_q_indices,
        BLOCK_SIZE=mask.block_size,
        mask_mod=mask.build_torch_mask_mod(),
    )


class AttentionMaskConfigBase(abc.ABC):
    """Tensor-free description of an attention-mask family.

    The expensive layout is built once per compatible attention stack; backends
    reconstruct lightweight runtime views from the shared state in each layer.
    """

    type: ClassVar[str]

    @abc.abstractmethod
    def build_attention_mask(
        self,
        *,
        sequence_offsets: Int[Tensor, " documents_plus_one"],
        kv_sequence_offsets: Int[Tensor, " documents_plus_one"],
        q_length: int,
        kv_length: int,
        causal: bool,
    ) -> AttentionMask:
        """Build the runtime state for this mask family."""


@pp_func_factory(physical_resource="GPU", op_name=BUILD_ATTENTION_MASK_TAG)
def build_segment_ids(
    sequence_offsets: Int[Tensor, " documents_plus_one"], total_length: int
) -> Int[Tensor, " total_length"]:
    """Expand cumulative document offsets into one document ID per packed token.

    Offsets start at zero and end at ``total_length``. Passing the known output
    size avoids a device synchronization inside ``repeat_interleave``.
    """
    sequence_lengths = sequence_offsets[1:] - sequence_offsets[:-1]
    return torch.repeat_interleave(
        torch.arange(
            sequence_lengths.numel(),
            dtype=torch.int32,
            device=sequence_offsets.device,
        ),
        sequence_lengths,
        output_size=total_length,
    )


def _document_mask(
    *,
    q_segment_ids: Int[Tensor, " q_length"],
    kv_segment_ids: Int[Tensor, " kv_length"],
    sequence_offsets: Int[Tensor, " documents_plus_one"],
    kv_sequence_offsets: Int[Tensor, " documents_plus_one"],
    causal: bool,
    q_idx: Int[Tensor, "..."],
    kv_idx: Int[Tensor, "..."],
    sliding_window: int | None = None,
) -> Bool[Tensor, "..."]:
    q_segment_idx = q_segment_ids[q_idx]
    kv_segment_idx = kv_segment_ids[kv_idx]
    same_segment = q_segment_idx == kv_segment_idx
    if not causal:
        return same_segment

    q_start = sequence_offsets[q_segment_idx]
    kv_start = kv_sequence_offsets[kv_segment_idx]
    q_local_idx = q_idx - q_start
    kv_local_idx = kv_idx - kv_start
    q_segment_length = sequence_offsets[q_segment_idx + 1] - q_start
    kv_segment_length = kv_sequence_offsets[kv_segment_idx + 1] - kv_start

    # Q is the suffix of its KV document when a cache supplies the prefix.
    distance = q_local_idx + kv_segment_length - q_segment_length - kv_local_idx
    if sliding_window is None:
        return same_segment & (distance >= 0)
    return same_segment & (distance >= 0) & (distance < sliding_window)


def build_document_mask_mod(
    *,
    sequence_offsets: Int[Tensor, " documents_plus_one"],
    kv_sequence_offsets: Int[Tensor, " documents_plus_one"],
    q_length: int,
    kv_length: int,
    causal: bool,
    sliding_window: int | None = None,
) -> TorchMaskMod:
    """Build document isolation with optional causality aligned at each KV end.

    Q and KV contain the same documents in the same order, but may have unequal
    lengths. A shorter Q document is treated as the suffix of its KV document.
    """
    assert causal or sliding_window is None, (
        "Non-causal sliding-window attention is valid, but the current "
        "Flex document mask only implements causal windows."
    )
    q_segment_ids = build_segment_ids(sequence_offsets, q_length)
    kv_segment_ids = build_segment_ids(kv_sequence_offsets, kv_length)

    def document_mask_mod(
        _batch_idx: Tensor,
        _head_idx: Tensor,
        q_idx: Tensor,
        kv_idx: Tensor,
    ) -> Tensor:
        return _document_mask(
            q_segment_ids=q_segment_ids,
            kv_segment_ids=kv_segment_ids,
            sequence_offsets=sequence_offsets,
            kv_sequence_offsets=kv_sequence_offsets,
            causal=causal,
            q_idx=q_idx,
            kv_idx=kv_idx,
            sliding_window=sliding_window,
        )

    return document_mask_mod


@dataclass(frozen=True, eq=False)
class DocumentAttentionMask(AttentionMask):
    """Isolate paired documents in independently packed Q and KV streams.

    Offsets include the terminal stream length; segment IDs map each token to
    an offset interval. Causal Q positions align with the end of their matching
    KV document, allowing a KV cache prefix without exposing later tokens.
    """

    sequence_offsets: Int[Tensor, " documents_plus_one"]
    kv_sequence_offsets: Int[Tensor, " documents_plus_one"]
    q_segment_ids: Int[Tensor, " q_length"]
    kv_segment_ids: Int[Tensor, " kv_length"]
    causal: bool

    def build_torch_mask_mod(self) -> TorchMaskMod:
        def mask_mod(
            _batch_idx: Tensor, _head_idx: Tensor, q_idx: Tensor, kv_idx: Tensor
        ) -> Tensor:
            return _document_mask(
                q_segment_ids=self.q_segment_ids,
                kv_segment_ids=self.kv_segment_ids,
                sequence_offsets=self.sequence_offsets,
                kv_sequence_offsets=self.kv_sequence_offsets,
                causal=self.causal,
                q_idx=q_idx,
                kv_idx=kv_idx,
            )

        return mask_mod


register_dataclass(
    DocumentAttentionMask,
    serialized_type_name=("ydt_core.nn.modules.attention.mask.DocumentAttentionMask"),
)


@dataclass(frozen=True, eq=False)
class SlidingWindowAttentionMask(DocumentAttentionMask):
    """Causal document-local window, including a right-aligned KV-cache prefix."""

    window_size: int

    def build_torch_mask_mod(self) -> TorchMaskMod:
        def mask_mod(
            _batch_idx: Tensor, _head_idx: Tensor, q_idx: Tensor, kv_idx: Tensor
        ) -> Tensor:
            return _document_mask(
                q_segment_ids=self.q_segment_ids,
                kv_segment_ids=self.kv_segment_ids,
                sequence_offsets=self.sequence_offsets,
                kv_sequence_offsets=self.kv_sequence_offsets,
                causal=self.causal,
                q_idx=q_idx,
                kv_idx=kv_idx,
                sliding_window=self.window_size,
            )

        return mask_mod


register_dataclass(
    SlidingWindowAttentionMask,
    serialized_type_name=(
        "ydt_core.nn.modules.attention.mask.SlidingWindowAttentionMask"
    ),
)


@pp_cpu_object_factory()
@attrs.define(slots=False)
class DocumentAttentionMaskConfig(AttentionMaskConfigBase):
    """Block-diagonal packed-document attention, optionally causal."""

    type: ClassVar[str] = "document"
    compile_mask: bool = attrs.field(default=False, kw_only=True)
    block_size: tuple[int, int] = attrs.field(
        default=(128, 128),
        validator=attrs.validators.deep_iterable(
            member_validator=attrs.validators.and_(
                attrs.validators.instance_of(int),
                attrs.validators.gt(0),
            ),
            iterable_validator=attrs.validators.and_(
                attrs.validators.instance_of(tuple),
                attrs.validators.min_len(2),
                attrs.validators.max_len(2),
            ),
        ),
    )

    def build_attention_mask(
        self,
        *,
        sequence_offsets: Int[Tensor, " documents_plus_one"],
        kv_sequence_offsets: Int[Tensor, " documents_plus_one"],
        q_length: int,
        kv_length: int,
        causal: bool,
    ) -> DocumentAttentionMask:
        q_segment_ids = build_segment_ids(sequence_offsets, q_length)
        # Keep distinct PP outputs: repeated leaves otherwise count as extra uses.
        kv_segment_ids = build_segment_ids(kv_sequence_offsets, kv_length)
        return build_flex_attention_mask(
            DocumentAttentionMask(
                sequence_offsets=sequence_offsets,
                kv_sequence_offsets=kv_sequence_offsets,
                q_segment_ids=q_segment_ids,
                kv_segment_ids=kv_segment_ids,
                causal=causal,
                q_length=q_length,
                kv_length=kv_length,
                block_size=self.block_size,
            ),
            device=sequence_offsets.device,
            compiled=self.compile_mask,
        )


@pp_cpu_object_factory()
@attrs.define(slots=False)
class _SlidingWindowAttentionMaskConfig(AttentionMaskConfigBase):
    """Internal Flex builder derived from GQA's window and document settings."""

    document_config: DocumentAttentionMaskConfig
    window_size: int

    def build_attention_mask(
        self,
        *,
        sequence_offsets: Int[Tensor, " documents_plus_one"],
        kv_sequence_offsets: Int[Tensor, " documents_plus_one"],
        q_length: int,
        kv_length: int,
        causal: bool,
    ) -> SlidingWindowAttentionMask:
        if not causal:
            raise ValueError("SlidingWindowAttentionMask requires causal=True.")
        return build_flex_attention_mask(
            SlidingWindowAttentionMask(
                sequence_offsets=sequence_offsets,
                kv_sequence_offsets=kv_sequence_offsets,
                q_segment_ids=build_segment_ids(sequence_offsets, q_length),
                kv_segment_ids=build_segment_ids(kv_sequence_offsets, kv_length),
                causal=causal,
                q_length=q_length,
                kv_length=kv_length,
                block_size=self.document_config.block_size,
                window_size=self.window_size,
            ),
            device=sequence_offsets.device,
            compiled=self.document_config.compile_mask,
        )


@pp_cpu_object_factory()
@attrs.define(slots=False)
class _PlaceholderAttentionMaskConfig(DocumentAttentionMaskConfig):
    """Temporary registry member until another mask config is implemented."""

    type: ClassVar[str] = "__placeholder__"


type AttentionMaskConfigRegistry = (
    DocumentAttentionMaskConfig | _PlaceholderAttentionMaskConfig
)

# Replace the private placeholder with the next production mask config.
configure_tagged_union(
    AttentionMaskConfigRegistry,
    cattrs.global_converter,
    tag_generator=lambda cls: cls.type,  # type: ignore[attr-defined]
    tag_name="type",
)


__all__ = [
    "AttentionMask",
    "AttentionMaskConfigBase",
    "AttentionMaskConfigRegistry",
    "DocumentAttentionMask",
    "DocumentAttentionMaskConfig",
    "SlidingWindowAttentionMask",
    "as_flex_block_mask",
    "build_flex_attention_mask",
    "build_segment_ids",
]
