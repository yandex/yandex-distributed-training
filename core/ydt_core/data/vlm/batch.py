# flake8: noqa: F722
from collections.abc import Sequence
from dataclasses import dataclass, field, fields, replace
from typing import ClassVar, Self, cast

import torch
from jaxtyping import Int
from torch.export import register_dataclass

from ydt_core.data.batch import (
    LMBatch,
    LMBatchBase,
    SequenceData,
    pad_first_dim_to_end,
)

from .patches import PatchSplitter
from .sample import VLMSample


@dataclass
class VLMBatch(LMBatchBase[VLMSample]):
    position_indices: Int[torch.Tensor, " t"] | Int[torch.Tensor, "t 3"] = field(
        kw_only=True
    )

    images: torch.Tensor | None = None
    image_grid_thw: torch.Tensor | None = None
    visual_position_indices: torch.Tensor | None = None
    visual_patch_image_sizes: torch.Tensor | None = None
    """Owning image's (t, h, w) grid per patch, shape [n_patches, 3].

    Unlike per-image grids, this metadata survives CP splitting within an image.
    Vision positional encoding uses only the spatial dimensions.
    """
    visual_max_position_idx: int = 0
    visual_sequence_data: SequenceData | None = None
    """ViT sequence metadata, populated at dispatch time when vision is balanced."""
    has_images: bool = True
    """Distinguish real images from dummy patches on text-only FSDP ranks.

    Dummy patches keep module calls and collectives aligned across ranks.
    """
    image_token_positions: torch.Tensor | None = None
    """Positions for injecting image embeddings into input_ids."""
    vision_balancing: bool = False
    """Whether images are kept on their source rank for vision dispatch."""
    cp_vision_slices: list[tuple[int, int]] | None = None
    """Slices of the gathered adapter output owned by this rank's text chunk.

    Classic CP gathers all vision embeddings before selecting these slices.
    With vision balancing, the dispatcher restores embeddings to text owners
    and this field stays None.
    """
    vision_pad_amount: int = 0
    """Number of padding patches appended to images for CP divisibility.

    These patches form a separate visual_sequence_data entry so that ViT
    attention isolates them. They must be trimmed from vision_features before
    the adapter so that adapter output token count matches the number of
    image_token_id placeholders in input_ids.
    """

    DEVICE_FIELDS: ClassVar[tuple[str, ...]] = (
        *LMBatchBase.DEVICE_FIELDS,
        "images",
        "visual_position_indices",
        "visual_patch_image_sizes",
        "visual_sequence_data",
        "image_token_positions",
    )

    def cp_split(self, cp_world_size: int) -> list[Self]:
        """Split text tokens and route vision inputs for context parallelism.

        Classic CP shards patches and selects a contiguous adapter-output slice
        per text chunk. With vision balancing, patches and grids stay on CP rank
        0 until dispatch. Image-token positions are local to each text chunk.
        """
        batches = super().cp_split(cp_world_size)
        assert self.image_token_positions is not None
        chunk_size = self.input_ids.size(0) // cp_world_size
        for rank, batch in enumerate(batches):
            start = rank * chunk_size
            positions = self.image_token_positions
            batch.image_token_positions = (
                positions[(positions >= start) & (positions < start + chunk_size)]
                - start
            )

        images = cast("torch.Tensor", self.images)
        if self.vision_balancing:
            image_grid_thw = cast("torch.Tensor", self.image_grid_thw)
            for rank, batch in enumerate(batches):
                batch.images = images if rank == 0 else images[:0]
                batch.image_grid_thw = (
                    image_grid_thw if rank == 0 else image_grid_thw[:0]
                )
            return batches

        vision_batch = self._pad_images_for_cp(cp_world_size)
        image_chunks = torch.chunk(
            cast("torch.Tensor", vision_batch.images), cp_world_size
        )
        position_chunks = torch.chunk(
            cast("torch.Tensor", vision_batch.visual_position_indices), cp_world_size
        )
        patch_size_chunks = torch.chunk(
            cast("torch.Tensor", vision_batch.visual_patch_image_sizes), cp_world_size
        )
        vision_offset = 0
        for rank, batch in enumerate(batches):
            assert batch.image_token_positions is not None
            vision_end = vision_offset + batch.image_token_positions.numel()
            batch.cp_vision_slices = [(vision_offset, vision_end)]
            vision_offset = vision_end
            batch.images = image_chunks[rank].contiguous()
            batch.visual_sequence_data = vision_batch.visual_sequence_data
            batch.vision_pad_amount = vision_batch.vision_pad_amount
            batch.visual_position_indices = position_chunks[rank].contiguous()
            batch.visual_patch_image_sizes = patch_size_chunks[rank].contiguous()
        return batches

    def _pad_images_for_cp(self, cp_world_size: int) -> Self:
        assert self.images is not None
        pad_amount = -self.images.size(0) % cp_world_size
        if pad_amount == 0:
            return self

        assert self.visual_sequence_data is not None
        assert self.visual_position_indices is not None
        assert self.visual_patch_image_sizes is not None
        pad_sizes = self.visual_patch_image_sizes.new_tensor(
            [[1, 1, pad_amount]]
        ).expand(pad_amount, -1)
        return replace(
            self,
            images=pad_first_dim_to_end(self.images, size=pad_amount),
            vision_pad_amount=self.vision_pad_amount + pad_amount,
            visual_sequence_data=self.visual_sequence_data.pad(pad_amount),
            visual_position_indices=pad_first_dim_to_end(
                self.visual_position_indices, size=pad_amount
            ),
            visual_patch_image_sizes=torch.cat(
                [self.visual_patch_image_sizes, pad_sizes], dim=0
            ),
        )

    @classmethod
    def from_list_of_samples(
        cls,
        samples: Sequence[VLMSample],
        *,
        vision_balancing: bool = False,
    ) -> Self:
        adapter_merge_size = samples[0].adapter_merge_size
        if any(sample.adapter_merge_size != adapter_merge_size for sample in samples):
            raise ValueError(
                "All VLM samples in a batch must have the same adapter_merge_size"
            )
        real_images = [sample.images for sample in samples if sample.images.size(0)]
        images_in_batch = torch.cat(real_images) if real_images else samples[0].images
        image_grid_thw = torch.cat([sample.image_grid_thw for sample in samples])
        patch_size = images_in_batch.size(-1)
        has_images = images_in_batch.size(0) > 0
        if not has_images and not vision_balancing:
            # Keep the classic FSDP path active even on ranks without real images.
            images_in_batch = images_in_batch.new_zeros(
                adapter_merge_size**2, 3, patch_size, patch_size
            )
            image_grid_thw = image_grid_thw.new_tensor(
                [[1, adapter_merge_size, adapter_merge_size]]
            )

        batch = LMBatch.from_list_of_samples(samples)
        image_positions: list[int] = []
        offset = 0
        for sample in samples:
            for start, length in sample.image_token_ranges:
                image_positions.extend(range(offset + start, offset + start + length))
            offset += sample.input_ids.size(0)
        image_token_positions = batch.input_ids.new_tensor(
            image_positions, dtype=torch.long
        )

        vlm_batch = cls(
            **{field.name: getattr(batch, field.name) for field in fields(batch)},
            images=images_in_batch,
            image_grid_thw=image_grid_thw,
            has_images=has_images,
            image_token_positions=image_token_positions,
            vision_balancing=vision_balancing,
        )

        if not vision_balancing:
            vlm_batch.visual_position_indices = PatchSplitter(
                patch_size, adapter_merge_size
            ).into_positions(image_grid_thw)
            vlm_batch.visual_max_position_idx = int(
                vlm_batch.visual_position_indices.max()
            )
            vlm_batch.visual_patch_image_sizes = image_grid_thw.repeat_interleave(
                image_grid_thw.prod(dim=1), dim=0
            )
            vlm_batch.visual_sequence_data = SequenceData.from_lengths(
                (image_grid_thw[:, 1] * image_grid_thw[:, 2]).to(torch.int32)
            )
            # Classic CP uses per-patch metadata; keep per-image grids off the device.
            vlm_batch.image_grid_thw = None
        return vlm_batch


register_dataclass(
    VLMBatch,
    serialized_type_name="ydt_core.data.vlm.batch.VLMBatch",
)
