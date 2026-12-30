import torch


class PatchSplitter:
    def __init__(self, patch_size: int, merge_size: int) -> None:
        self.patch_size = patch_size
        self.merge_size = merge_size

    def _num_patches(self, images: torch.Tensor) -> tuple[int, int]:
        block_size = self.patch_size * self.merge_size
        _, _, height, width = images.shape
        assert height % block_size == 0 and width % block_size == 0
        num_vertical_patches, num_horizontal_patches = (
            height // self.patch_size,
            width // self.patch_size,
        )
        return num_vertical_patches, num_horizontal_patches

    def into_grid_thw(self, images: torch.Tensor) -> torch.Tensor:
        batch_size = images.size(0)
        num_vertical_patches, num_horizontal_patches = self._num_patches(images)
        return torch.LongTensor(
            [[1, num_vertical_patches, num_horizontal_patches]]
        ).repeat_interleave(batch_size, dim=0)

    def into_patches(self, images: torch.Tensor) -> torch.Tensor:
        num_vertical_patches, num_horizontal_patches = self._num_patches(images)
        batch_size, channels, _, _ = images.size()
        patches = (
            images.view(
                batch_size,
                channels,
                num_vertical_patches // self.merge_size,
                self.merge_size,
                self.patch_size,
                num_horizontal_patches // self.merge_size,
                self.merge_size,
                self.patch_size,
            )  # [b x c x (nv // m) x m x p x (nh // m) x m x p]
            .permute(
                0, 2, 5, 3, 6, 1, 4, 7
            )  # [b x (nv // m) x (nh // m) x m x m x c x p x p]
            .reshape(
                (
                    batch_size * num_vertical_patches * num_horizontal_patches,
                    channels,
                    self.patch_size,
                    self.patch_size,
                )
            )  # [(b x (nv // m) x (nh // m) x m x m) x c x p x p] = [(b x nv x nh) x c x p x p]
        )
        return patches

    def into_positions(self, image_grid_thw: torch.Tensor) -> torch.Tensor:
        if image_grid_thw.device != torch.device("cpu"):
            raise RuntimeError(
                f"Expected image_grid_thw to be on cpu, but got on {image_grid_thw.device} device"
            )

        total_tokens = sum(t * h * w for t, h, w in image_grid_thw)
        position_ids = torch.empty(total_tokens, 2, dtype=torch.long)
        offset = 0
        for t, h, w in image_grid_thw:
            if h % self.merge_size != 0:
                raise RuntimeError(
                    f"Image height ({h}) must be divisible by merge size ({self.merge_size})"
                )

            if w % self.merge_size != 0:
                raise RuntimeError(
                    f"Image width ({w}) must be divisible by merge size ({self.merge_size})"
                )

            positions = torch.cartesian_prod(torch.arange(h), torch.arange(w))
            positions = positions.reshape(
                h // self.merge_size,
                self.merge_size,
                w // self.merge_size,
                self.merge_size,
                2,
            )
            positions = positions.permute(0, 2, 1, 3, 4).reshape(-1, 2)
            if t > 1:
                positions = positions.repeat(t, 1)
            num_tokens = positions.size(0)
            position_ids[offset : offset + num_tokens] = positions
            offset += num_tokens

        if offset != total_tokens:
            raise RuntimeError(
                f"The number of processed image tokens ({offset}) != the expected number ({total_tokens})"
            )

        return position_ids
