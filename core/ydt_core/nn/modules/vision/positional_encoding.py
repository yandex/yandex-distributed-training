# flake8: noqa: F722


import attrs
import torch
import torch.nn as nn
import tyro
from beartype import beartype
from jaxtyping import Float, Int

from ydt_core.jaxtyping import jaxtyped
from ydt_core.nn.modules import ModuleBase, ModuleConfigBase


@attrs.define(slots=False)
class LearnablePositionalEncodingConfig(
    ModuleConfigBase["LearnablePositionalEncoding"]
):
    """Learnable position embeddings."""

    num_positions: int = tyro.MISSING
    hidden_size: int = tyro.MISSING
    spatial_merge_size: int = 1

    def build_module(self) -> "LearnablePositionalEncoding":
        return LearnablePositionalEncoding(self)


class LearnablePositionalEncoding(ModuleBase):
    """Learnable position embeddings."""

    def __init__(self, config: LearnablePositionalEncodingConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.num_positions, config.hidden_size)
        self.num_positions = config.num_positions
        self.hidden_size = config.hidden_size
        self.spatial_merge_size = config.spatial_merge_size
        self.num_grid_per_side = int(self.num_positions**0.5)

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        x: Float[torch.Tensor, "batch {self.hidden_size}"],
        patch_image_sizes: Int[torch.Tensor, "batch {3}"],
        position_indices: Int[torch.Tensor, "batch {2}"],
    ) -> Float[torch.Tensor, "batch {self.hidden_size}"]:
        """Apply positional encoding to embeddings.

        Args:
            x: Input embeddings [batch, hidden]
            patch_image_sizes: Per-patch (t, h, w) grid of the owning image [batch, 3];
                only (h, w) are used here, the temporal dim is ignored
            position_indices: Tensor with patch positions [batch, 2]

        Returns:
            Embeddings with positional encoding applied
        """
        pos_embed: torch.Tensor = self.fast_pos_embed_interpolate(
            patch_image_sizes, position_indices
        )
        return x + pos_embed

    @jaxtyped(typechecker=beartype)
    def fast_pos_embed_interpolate(
        self,
        patch_image_sizes: Int[torch.Tensor, "batch {3}"],
        position_indices: Int[torch.Tensor, "batch {2}"],
    ) -> Float[torch.Tensor, "batch {self.hidden_size}"]:
        embed_dtype = self.embedding.weight.dtype

        side = self.num_grid_per_side
        side_minus_1 = float(side - 1)

        # patch_image_sizes is (t, h, w); positional encoding is 2D, ignore the temporal dim.
        h = patch_image_sizes[:, 1]
        w = patch_image_sizes[:, 2]

        pos_h = position_indices[:, 0].to(torch.float32)
        pos_w = position_indices[:, 1].to(torch.float32)

        h_float = h.to(torch.float32)
        w_float = w.to(torch.float32)

        denom_h = torch.where(h > 1, h_float - 1.0, torch.ones_like(h_float))
        denom_w = torch.where(w > 1, w_float - 1.0, torch.ones_like(w_float))
        h_coord = torch.where(
            h > 1, pos_h * side_minus_1 / denom_h, pos_h.new_zeros(())
        )
        w_coord = torch.where(
            w > 1, pos_w * side_minus_1 / denom_w, pos_w.new_zeros(())
        )

        h_coord = h_coord.clamp(0.0, side_minus_1)
        w_coord = w_coord.clamp(0.0, side_minus_1)

        h_floor = h_coord.to(torch.long)
        w_floor = w_coord.to(torch.long)
        h_ceil = (h_floor + 1).clamp(max=side - 1)
        w_ceil = (w_floor + 1).clamp(max=side - 1)

        dh = h_coord - h_floor.to(torch.float32)
        dw = w_coord - w_floor.to(torch.float32)

        indices = torch.stack(
            (
                h_floor * side + w_floor,
                h_floor * side + w_ceil,
                h_ceil * side + w_floor,
                h_ceil * side + w_ceil,
            ),
            dim=0,
        )

        weights = torch.stack(
            (
                (1.0 - dh) * (1.0 - dw),
                (1.0 - dh) * dw,
                dh * (1.0 - dw),
                dh * dw,
            ),
            dim=0,
        ).to(dtype=embed_dtype)

        pos_embeds = self.embedding(indices) * weights[:, :, None]
        return pos_embeds.sum(dim=0)

    @jaxtyped(typechecker=beartype)
    def interpolate_2d_and_set(
        self,
        image_grid_thw: Int[torch.Tensor, "images {3}"],
        position_indices: Int[torch.Tensor, "batch {2}"],
    ) -> None:
        assert image_grid_thw.shape == (1, 3), "Please provide unbatched image_grid_thw"
        num_patches = position_indices.shape[0]
        patch_image_sizes = image_grid_thw.expand(num_patches, 3)
        new_pos_embed = self.fast_pos_embed_interpolate(
            patch_image_sizes, position_indices
        )
        self.num_positions = int(image_grid_thw.prod().item())
        self.num_grid_per_side = int(self.num_positions**0.5)
        requires_grad = self.embedding.weight.requires_grad
        self.embedding = nn.Embedding(self.num_positions, self.hidden_size)
        self.embedding.weight = nn.Parameter(new_pos_embed, requires_grad=requires_grad)
