from abc import abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import attrs
import torch
import tyro

from ydt_core.data.item import (
    YDT_INDEX_KEY,
    YDT_SOURCE_INDEX_KEY,
    YDT_SOURCE_TAGS_KEY,
    Item,
)
from ydt_core.data.mappers import MapperConfigProtocol, MapperProtocol
from ydt_core.data.vlm.patches import PatchSplitter
from ydt_core.data.vlm.sample import VLMSample

if TYPE_CHECKING:
    from renderers import MultiModalData


def validate_and_get_image_ranges(
    input_ids: torch.Tensor,
    images: torch.Tensor,
    grid: torch.Tensor,
    *,
    patch_size: int,
    adapter_merge_size: int,
    image_token_id: int,
) -> tuple[tuple[int, int], ...]:
    positions = (input_ids == image_token_id).nonzero(as_tuple=True)[0].cpu()
    if images.shape[1:] != (3, patch_size, patch_size):
        raise ValueError(
            "Images must have shape [n_patches, 3, patch_size, patch_size]"
        )
    if grid.shape[1:] != (3,):
        raise ValueError("Image grids must have shape [n_images, 3]")
    if (
        grid.device.type != "cpu"
        or grid.is_floating_point()
        or grid.is_complex()
        or grid.dtype == torch.bool
    ):
        raise ValueError("Image grids must be integer tensors on CPU")
    if (grid <= 0).any() or (grid[:, 1:] % adapter_merge_size).any():
        raise ValueError(
            "Image grids must be positive and spatially divisible by adapter_merge_size"
        )
    patch_counts = grid.prod(dim=1)
    if int(patch_counts.sum()) != images.size(0):
        raise ValueError("Image patch count does not match image_grid_thw")
    lengths = (patch_counts // adapter_merge_size**2).tolist()
    if sum(lengths) != positions.numel():
        raise ValueError("Image embeddings count must match image placeholder tokens")
    ranges = []
    for chunk in torch.split(positions, lengths):
        start = int(chunk[0])
        if int(chunk[-1]) - start + 1 != chunk.numel():
            raise ValueError("Each image must occupy a contiguous placeholder range")
        ranges.append((start, chunk.numel()))
    return tuple(ranges)


@attrs.define(slots=False)
class VLMImageMapperConfig(MapperConfigProtocol[Item, VLMSample]):
    patch_size: int = attrs.field(default=16, validator=attrs.validators.gt(0))
    adapter_merge_size: int = attrs.field(default=2, validator=attrs.validators.gt(0))
    image_token_id: int = 129024

    @abstractmethod
    def build_map_fn(self) -> Callable[[Item], VLMSample]: ...


@attrs.define(slots=False)
class PreTokenizedItemToVLMSampleMapperConfig(VLMImageMapperConfig):
    input_tokens_key: str = "input_tokens"
    labels_key: str = "labels"
    loss_mask_key: str = "loss_mask"
    images_key: str = "image"
    images_metainfo_key: str = "image_metainfo"
    per_token_loss_weights_key: str = "token_weights"

    def build_map_fn(self) -> "PreTokenizedItemToVLMSampleMapper":
        return PreTokenizedItemToVLMSampleMapper(self)


class PreTokenizedItemToVLMSampleMapper(MapperProtocol[Item, VLMSample]):
    def __init__(self, config: PreTokenizedItemToVLMSampleMapperConfig):
        self.config = config

    def __call__(self, item: Item) -> VLMSample:
        config = self.config
        input_ids = torch.as_tensor(item[config.input_tokens_key])
        images = item.get(config.images_key)
        metainfo = item.get(config.images_metainfo_key)
        patches = torch.empty(0, 3, config.patch_size, config.patch_size)
        grid = torch.empty(0, 3, dtype=torch.long)
        tensors = (
            [torch.as_tensor(image) for image in images if len(image)]
            if images is not None
            else []
        )
        if tensors:
            if metainfo is not None and len(metainfo.get("num_vertical_patches", [])):
                height = torch.as_tensor(
                    metainfo["num_vertical_patches"], dtype=torch.long
                )
                width = torch.as_tensor(
                    metainfo["num_horizontal_patches"], dtype=torch.long
                )
                grid = torch.stack([torch.ones_like(height), height, width], dim=1)
                patches = torch.cat(tensors)
            else:
                splitter = PatchSplitter(config.patch_size, config.adapter_merge_size)
                grid = torch.cat([splitter.into_grid_thw(image) for image in tensors])
                patches = torch.cat([splitter.into_patches(image) for image in tensors])
        loss_mask = item.get(config.loss_mask_key)
        weights = item.get(config.per_token_loss_weights_key)
        return VLMSample(
            adapter_merge_size=config.adapter_merge_size,
            input_ids=input_ids,
            position_indices=torch.arange(len(input_ids)),
            labels=torch.as_tensor(item[config.labels_key]),
            loss_mask=torch.as_tensor(loss_mask, dtype=torch.bool)
            if loss_mask is not None
            else None,
            per_token_loss_weights=torch.as_tensor(weights)
            if weights is not None
            else None,
            images=patches,
            image_grid_thw=grid,
            image_token_ranges=validate_and_get_image_ranges(
                input_ids,
                patches,
                grid,
                patch_size=config.patch_size,
                adapter_merge_size=config.adapter_merge_size,
                image_token_id=config.image_token_id,
            ),
            index=item[YDT_INDEX_KEY],
            source_index=item[YDT_SOURCE_INDEX_KEY],
            source_tags=item[YDT_SOURCE_TAGS_KEY],
        )


@attrs.define(slots=False)
class RendererItemToVLMSampleMapperConfig(VLMImageMapperConfig):
    image_token_id: int = tyro.MISSING
    tokens_key: str = "tokens"
    multi_modal_data_key: str = "multi_modal_data"
    loss_mask_key: str | None = "loss_mask"

    def build_map_fn(self) -> "RendererItemToVLMSampleMapper":
        return RendererItemToVLMSampleMapper(self)


class RendererItemToVLMSampleMapper(MapperProtocol[Item, VLMSample]):
    def __init__(self, config: RendererItemToVLMSampleMapperConfig):
        self.config = config

    def __call__(self, item: Item) -> VLMSample:
        config = self.config
        input_ids = item[config.tokens_key][:-1]
        data = cast("MultiModalData | None", item[config.multi_modal_data_key])
        patches = torch.empty(0, 3, config.patch_size, config.patch_size)
        grid = torch.empty(0, 3, dtype=torch.long)
        declared_ranges: tuple[tuple[int, int], ...] = ()
        if data is not None:
            if any(
                items
                for modality, items in data.mm_items.items()
                if modality != "image"
            ):
                raise ValueError("VLM supports only image multimodal items")
            images = data.mm_items.get("image", [])
            if images:
                pixel_values = torch.cat(
                    [torch.as_tensor(image["pixel_values"]) for image in images]
                )
                # Static-image temporal slices from the HF processor are duplicates.
                patches = (
                    pixel_values.reshape(
                        pixel_values.size(0),
                        3,
                        -1,
                        config.patch_size,
                        config.patch_size,
                    )
                    .select(dim=2, index=0)
                    .contiguous()
                )
                grid = torch.cat(
                    [torch.as_tensor(image["image_grid_thw"]) for image in images]
                )
            declared_ranges = tuple(
                (p.offset, p.length) for p in data.mm_placeholders.get("image", [])
            )
        ranges = validate_and_get_image_ranges(
            input_ids,
            patches,
            grid,
            patch_size=config.patch_size,
            adapter_merge_size=config.adapter_merge_size,
            image_token_id=config.image_token_id,
        )
        if ranges != declared_ranges:
            raise ValueError(
                "Renderer image placeholders do not match the normalized images and input_ids"
            )
        loss_mask = (
            item.get(config.loss_mask_key) if config.loss_mask_key is not None else None
        )
        return VLMSample(
            adapter_merge_size=config.adapter_merge_size,
            input_ids=input_ids,
            position_indices=torch.arange(len(input_ids)),
            labels=item[config.tokens_key][1:],
            loss_mask=loss_mask[1:] if loss_mask is not None else None,
            images=patches,
            image_grid_thw=grid,
            image_token_ranges=ranges,
            index=item[YDT_INDEX_KEY],
            source_index=item[YDT_SOURCE_INDEX_KEY],
            source_tags=item[YDT_SOURCE_TAGS_KEY],
        )
