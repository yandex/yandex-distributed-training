from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

import torch
from ydt_core.data.batch import LMBatch, SequenceData
from ydt_core.data.mappers.item_to_sample.vlm import validate_and_get_image_ranges
from ydt_core.data.mappers.sample_to_sample.vlm.position_encoding import multimodal_position_indices
from ydt_core.data.vlm.batch import VLMBatch
from ydt_core.data.vlm.patches import PatchSplitter

from .language_model import build_lm_batch

if TYPE_CHECKING:
    from ydt_core.nn.models.vlm.qwen35_moe import Qwen35MoEVLMConfig
    from ydt_core.nn.models.vlm.qwen38 import Qwen38VLMConfig

    from ydt_rl.batch.policy import PolicyBatch


@dataclass(frozen=True)
class QwenVLMBatchBuilderBase[ConfigT: Qwen35MoEVLMConfig | Qwen38VLMConfig]:
    config: ConfigT
    router_replay: bool = False

    def build(self, batch: PolicyBatch) -> VLMBatch:
        return self._with_images(
            build_lm_batch(batch, router_replay=self.router_replay),
            batch.offsets.tolist(),
            batch.multi_modal_inputs,
            position_indices=batch.position_ids if batch.position_ids.ndim == 2 else None,
        )

    def _with_images(
        self,
        lm_batch: LMBatch,
        sequence_offsets: list[int],
        multi_modal_inputs: tuple[dict[str, Any] | None, ...] | None,
        *,
        position_indices: torch.Tensor | None = None,
    ) -> VLMBatch:
        config = self.config
        embeddings = config.vision_encoder.vision_embeddings
        patch_size = embeddings.patch_size
        num_channels = embeddings.num_channels
        merge_size = config.adapter.spatial_merge_size
        image_token_id = config.image_token_id
        multi_modal_inputs = multi_modal_inputs or (None,) * (len(sequence_offsets) - 1)
        if any(
            inputs is not None and ("pixel_values_videos" in inputs or "video_grid_thw" in inputs)
            for inputs in multi_modal_inputs
        ):
            raise NotImplementedError("YDT VLM does not support video inputs")

        sample_ranges = []
        image_positions: list[int] = []
        sample_patches = []
        sample_grids = []
        for sample_index, inputs in enumerate(multi_modal_inputs):
            start, end = sequence_offsets[sample_index : sample_index + 2]
            patches = torch.empty(0, num_channels, patch_size, patch_size)
            grid = torch.empty(0, 3, dtype=torch.long)
            if inputs is not None and "pixel_values" in inputs:
                pixel_values = torch.as_tensor(inputs["pixel_values"])
                grid = torch.as_tensor(inputs["image_grid_thw"], device="cpu", dtype=torch.long)
                if pixel_values.ndim != 2 or pixel_values.size(0) != int(grid.prod(dim=1).sum()):
                    raise ValueError(f"Sample {sample_index} patch tensor does not match image grid")
                # Static-image temporal slices from the HF processor are duplicates.
                patches = pixel_values.reshape(
                    pixel_values.size(0), num_channels, -1, patch_size, patch_size
                )[:, :, 0].contiguous()
            ranges = validate_and_get_image_ranges(
                lm_batch.input_ids[start:end],
                patches,
                grid,
                patch_size=patch_size,
                adapter_merge_size=merge_size,
                image_token_id=image_token_id,
            )
            sample_ranges.append(ranges)
            if patches.size(0):
                sample_patches.append(patches)
            sample_grids.append(grid)
            for offset, length in ranges:
                image_positions.extend(range(start + offset, start + offset + length))
        patches = (
            torch.cat(sample_patches)
            if sample_patches
            else torch.empty(0, num_channels, patch_size, patch_size)
        )
        grid = torch.cat(sample_grids)
        has_images = patches.size(0) > 0
        if not has_images:
            # FSDP ranks without images still execute the vision tower and patch merger.
            patches = patches.new_zeros(merge_size**2, num_channels, patch_size, patch_size)
            grid = grid.new_tensor([[1, merge_size, merge_size]])

        if position_indices is None:
            position_indices = torch.cat(
                [
                    multimodal_position_indices(end - start, merge_size, sample_grid, ranges)
                    for start, end, sample_grid, ranges in zip(
                        sequence_offsets[:-1], sequence_offsets[1:], sample_grids, sample_ranges, strict=True
                    )
                ]
            )
        visual_position_indices = PatchSplitter(patch_size, merge_size).into_positions(grid)
        lm_fields = {field.name: getattr(lm_batch, field.name) for field in fields(lm_batch)}
        lm_fields["position_indices"] = position_indices
        lm_fields["max_position_idx"] = int(position_indices.max().item())
        model_batch = VLMBatch(
            **lm_fields,
            images=patches,
            image_grid_thw=grid,
            visual_position_indices=visual_position_indices,
            visual_patch_image_sizes=grid.repeat_interleave(grid.prod(dim=1), dim=0),
            visual_max_position_idx=int(visual_position_indices.max().item()),
            visual_sequence_data=SequenceData.from_lengths((grid[:, 1] * grid[:, 2]).to(torch.int32)),
            has_images=has_images,
            image_token_positions=lm_batch.input_ids.new_tensor(image_positions, dtype=torch.long),
        )
        model_batch.image_grid_thw = None
        return model_batch
