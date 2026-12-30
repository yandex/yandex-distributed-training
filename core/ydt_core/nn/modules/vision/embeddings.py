# flake8: noqa: F722
import math
from collections.abc import Iterable, Sequence
from typing import Any, ClassVar

import attrs
import torch
import torch.nn as nn
import tyro
from beartype import beartype
from jaxtyping import Float, Int

from ydt_core.adapters import ModuleWithHFStateDictAdapter, get_named_parameters
from ydt_core.experimental.distributed.pipeline_parallel.common import (
    VISION_EMBEDDING_TAG,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_module_factory,
)
from ydt_core.experimental.optim.optimizers2d.optimizer2d_module import (
    Optimizer2dModule,
)
from ydt_core.experimental.optim.optimizers2d.param import Optimizer2DParam
from ydt_core.hf_format import HFFormat
from ydt_core.jaxtyping import jaxtyped
from ydt_core.nn import flops
from ydt_core.nn.modules import ModuleBase, ModuleConfigBase, replace_if_missing

from .positional_encoding import (
    LearnablePositionalEncodingConfig,
)


def fill_positional_encoding_defaults(
    positional_encoding: LearnablePositionalEncodingConfig,
    self: "VisionEmbeddingsConfig",
) -> LearnablePositionalEncodingConfig:
    return replace_if_missing(
        positional_encoding,
        num_positions=self.num_positions,
        hidden_size=self.hidden_size,
    )


@attrs.define(slots=False)
class VisionEmbeddingsConfig(ModuleConfigBase["VisionEmbeddings"]):
    hidden_size: int = tyro.MISSING
    temporal_patch_size: ClassVar[int] = 1
    patch_size: int = 14
    num_channels: int = 3
    num_positions: int = 1024
    patch_embedding_bias: bool = False

    positional_encoding: LearnablePositionalEncodingConfig | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(
            attrs.Converter(fill_positional_encoding_defaults, takes_self=True)  # type: ignore[misc, call-overload]
        ),
    )

    def build_module(self) -> "VisionEmbeddings":
        return VisionEmbeddings(self)

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        """Patch projection computes forward and dW; raw pixels need no gradient."""
        return flops.linear(
            sum(sequence_lengths),
            self.num_channels * self.temporal_patch_size * self.patch_size**2,
            self.hidden_size,
            input_grad=False,
            precision=precision.without_fp8(),
        )


@pp_module_factory(physical_resource="GPU", op_name=VISION_EMBEDDING_TAG)
class VisionEmbeddings(ModuleBase, ModuleWithHFStateDictAdapter):
    """Embedding layer for vision transformers."""

    def __init__(self, config: VisionEmbeddingsConfig) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.patch_size = config.patch_size
        self.num_positions = config.num_positions

        self.patch_embedding: nn.Conv2d | nn.Conv3d = nn.Conv2d(
            in_channels=config.num_channels,
            out_channels=self.hidden_size,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=config.patch_embedding_bias,
            padding="valid",
        )

        if config.positional_encoding is not None:
            self.positional_encoding = config.positional_encoding.build_module()

    def init_weights(self) -> None:
        nn.init.xavier_uniform_(self.patch_embedding.weight)
        if self.patch_embedding.bias is not None:
            nn.init.zeros_(self.patch_embedding.bias)
        if self.config.positional_encoding is not None:
            self.positional_encoding.init_weights()

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        pixel_values: Float[torch.Tensor, "b c {self.patch_size} {self.patch_size}"],
        patch_image_sizes: Int[torch.Tensor, "b {3}"],
        position_indices: Int[torch.Tensor, "b {2}"],
    ) -> Float[torch.Tensor, "b d"]:
        target_dtype = self.patch_embedding.weight.dtype
        patch_embeds = self.patch_embedding(pixel_values.to(dtype=target_dtype))
        embeddings = patch_embeds.view(-1, self.hidden_size)

        if self.config.positional_encoding is not None:
            embeddings = self.positional_encoding(
                embeddings, patch_image_sizes, position_indices
            )
        return embeddings

    def interpolate_2d_pos_embeddings(self, num_positions: int) -> None:
        if num_positions == self.num_positions:
            return

        if self.config.positional_encoding is not None:
            num_grids = int(num_positions**0.5)
            assert num_grids**2 == num_positions, (
                "Provided num_positions should be a square"
            )
            self.positional_encoding.interpolate_2d_and_set(
                image_grid_thw=torch.LongTensor([[1, num_grids, num_grids]]),
                position_indices=torch.cartesian_prod(
                    torch.arange(num_grids), torch.arange(num_grids)
                ),
            )

            self.num_positions = num_positions

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {
            **{
                fqn: tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith("patch_embedding.")
            },
            **{
                f"positional_encoding.embedding.{fqn.removeprefix('position_embedding.')}": tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith("position_embedding.")
            },
        }

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {
            **{
                fqn: tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith("patch_embedding.")
            },
            **{
                f"position_embedding.{fqn.removeprefix('positional_encoding.embedding.')}": tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith("positional_encoding.embedding.")
            },
        }

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> Iterable[str]:
        return {
            *(
                f"patch_embedding.{fqn}"
                for fqn, _ in get_named_parameters(self.patch_embedding)
            ),
            *(
                f"position_embedding.{fqn}"
                for fqn, _ in get_named_parameters(self.positional_encoding.embedding)
            ),
        }


@attrs.define(slots=False)
class Qwen35VisionEmbeddingsConfig(VisionEmbeddingsConfig):
    temporal_patch_size: ClassVar[int] = 2

    def build_module(self) -> "Qwen35VisionEmbeddings":
        return Qwen35VisionEmbeddings(self)


@pp_module_factory(physical_resource="GPU", op_name=VISION_EMBEDDING_TAG)
class Qwen35VisionEmbeddings(Optimizer2dModule, VisionEmbeddings):
    """Qwen3.5 vision embeddings.

    HF stores ``patch_embed.proj.weight`` as a Conv3d kernel with a temporal
    dimension of size 2; YDT keeps the full Conv3d kernel.
    Positional encoding is stored under ``pos_embed.weight``.
    """

    temporal_patch_size = Qwen35VisionEmbeddingsConfig.temporal_patch_size

    def __init__(self, config: Qwen35VisionEmbeddingsConfig) -> None:
        super().__init__(config)
        self.patch_embedding = nn.Conv3d(
            in_channels=config.num_channels,
            out_channels=self.hidden_size,
            kernel_size=(self.temporal_patch_size, self.patch_size, self.patch_size),
            stride=(self.temporal_patch_size, self.patch_size, self.patch_size),
            bias=config.patch_embedding_bias,
            padding="valid",
        )

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        pixel_values: Float[torch.Tensor, "b c {self.patch_size} {self.patch_size}"],
        patch_image_sizes: Int[torch.Tensor, "b {3}"],
        position_indices: Int[torch.Tensor, "b {2}"],
    ) -> Float[torch.Tensor, "b d"]:
        patches = pixel_values.unsqueeze(2).expand(
            -1, -1, self.temporal_patch_size, -1, -1
        )
        patch_embeds = self.patch_embedding(
            patches.to(dtype=self.patch_embedding.weight.dtype)
        )
        embeddings = patch_embeds.view(-1, self.hidden_size)
        if self.config.positional_encoding is not None:
            embeddings = self.positional_encoding(
                embeddings, patch_image_sizes, position_indices
            )
        return embeddings

    def transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, Optimizer2DParam]:
        result: dict[str, Optimizer2DParam] = {}
        for name, tensor in state_dict.items():
            if name == "patch_embedding.weight.G_full":
                matrix_shape = (tensor.shape[0], math.prod(tensor.shape[1:]))
                matrix = (
                    tensor
                    if hasattr(tensor, "_local_tensor")
                    else tensor.reshape(matrix_shape)
                )
                result[name] = Optimizer2DParam(matrix, shape=matrix_shape)
            else:
                result[name] = Optimizer2DParam(tensor)
        return result

    def reverse_transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        return {
            name: tensor.reshape(self.patch_embedding.weight.shape)
            if name == "patch_embedding.weight.G_full"
            else tensor
            for name, tensor in state_dict.items()
        }

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {
            **{
                f"patch_embedding.{fqn.removeprefix('patch_embed.proj.')}": (tensor)
                for fqn, tensor in state_dict.items()
                if fqn.startswith("patch_embed.proj.")
            },
            **{
                f"positional_encoding.embedding.{fqn.removeprefix('pos_embed.')}": tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith("pos_embed.")
            },
        }

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {
            **{
                f"patch_embed.proj.{fqn.removeprefix('patch_embedding.')}": (tensor)
                for fqn, tensor in state_dict.items()
                if fqn.startswith("patch_embedding.")
            },
            **{
                f"pos_embed.{fqn.removeprefix('positional_encoding.embedding.')}": tensor
                for fqn, tensor in state_dict.items()
                if fqn.startswith("positional_encoding.embedding.")
            },
        }

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> Iterable[str]:
        return (
            *(
                f"patch_embed.proj.{fqn}"
                for fqn, _ in get_named_parameters(self.patch_embedding)
            ),
            *(
                f"pos_embed.{fqn}"
                for fqn, _ in get_named_parameters(self.positional_encoding.embedding)
            ),
        )
