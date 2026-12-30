import torch

from .rope import PixtralRotaryConfig, RoPE

__all__ = ["PixtralRotaryConfig", "PixtralRotaryEmbedding"]


class PixtralRotaryEmbedding(RoPE):
    def forward(
        self,
        xq: torch.Tensor,
        xk: torch.Tensor,
        /,
        *,
        position_indices: torch.Tensor,
        max_position_idx: int,
        kv_position_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.maybe_extend_freq_cis(max_position_idx, device=position_indices.device)

        def rotate(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
            if positions.shape != (x.shape[0], 2):
                raise ValueError("Pixtral rotary requires (height, width) positions")
            cos = (
                torch.cat(
                    (self.cos[positions[:, 0], 0::2], self.cos[positions[:, 1], 1::2]),
                    dim=-1,
                )
                .unsqueeze(1)
                .to(x.dtype)
            )
            sin = (
                torch.cat(
                    (self.sin[positions[:, 0], 0::2], self.sin[positions[:, 1], 1::2]),
                    dim=-1,
                )
                .unsqueeze(1)
                .to(x.dtype)
            )
            first, second = x.chunk(2, dim=-1)
            return torch.cat(
                (first * cos - second * sin, second * cos + first * sin), dim=-1
            )

        return rotate(xq, position_indices), rotate(
            xk, position_indices if kv_position_indices is None else kv_position_indices
        )
