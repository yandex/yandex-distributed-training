# flake8: noqa: F722
from collections.abc import Iterable, Sequence
from typing import Any, ClassVar, Generic, Self, TypeVar, cast

import attrs
import torch
import tyro
from beartype import beartype
from jaxtyping import Float, Int

from ydt_core.adapters import ModuleWithHFStateDictAdapter
from ydt_core.data.batch import SequenceData
from ydt_core.distributed.activation_checkpointing import (
    ActivationCheckpointingConfig,
    unwrap_module,
)
from ydt_core.distributed.context_parallel import CPConfig, CPModule
from ydt_core.experimental.distributed.pipeline_parallel.common import (
    VLM_CONTIGUOUS_VIEW_TAG,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_func_factory,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.stage_controller import (
    annotate_dynamic_tensor,
)
from ydt_core.experimental.optim.optimizers2d.optimizer2d_module import (
    Optimizer2dModule,
)
from ydt_core.experimental.optim.optimizers2d.param import Optimizer2DParam
from ydt_core.hf_format import HFFormat
from ydt_core.jaxtyping import jaxtyped
from ydt_core.nn import flops
from ydt_core.nn.modules import ModuleBase, ModuleConfigBase, replace_if_missing
from ydt_core.nn.modules.transformer import (
    TransformerBlockDict,
    fill_dense_block_defaults,
)

from .block import (
    ViTTransformerBlock,
    ViTTransformerBlockConfig,
    ViTTransformerBlockConfigBase,
)
from .embeddings import VisionEmbeddingsConfig


def fill_vision_embeddings_defaults(
    vision_embeddings: VisionEmbeddingsConfig,
    self: "VisionTransformerConfig",
) -> VisionEmbeddingsConfig:
    return replace_if_missing(vision_embeddings, hidden_size=self.dim)


VisionTransformerModuleT_co = TypeVar(
    "VisionTransformerModuleT_co", bound="VisionTransformer", covariant=True
)


@attrs.define(slots=False)
class VisionTransformerConfigBase(
    ModuleConfigBase[VisionTransformerModuleT_co],
    Generic[VisionTransformerModuleT_co],  # noqa: UP046
):
    dim: int = tyro.MISSING
    bias: bool = tyro.MISSING

    vision_embeddings: VisionEmbeddingsConfig = attrs.field(
        factory=VisionEmbeddingsConfig,
        converter=attrs.Converter(fill_vision_embeddings_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )
    n_layers: int = tyro.MISSING
    block: ViTTransformerBlockConfigBase[ViTTransformerBlock] = attrs.field(
        kw_only=True,
        converter=attrs.Converter(fill_dense_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        precision = precision.without_fp8()
        return self.vision_embeddings.flops_per_batch(
            sequence_lengths, precision=precision
        ) + self.n_layers * self.block.flops_per_batch(
            sequence_lengths, precision=precision
        )

    def recompute_flops_per_batch(
        self,
        sequence_lengths: Sequence[int],
        config: ActivationCheckpointingConfig | None = None,
        *,
        precision: flops.FlopPrecision = flops.DEFAULT_PRECISION,
    ) -> flops.FlopCount:
        if config is None:
            return flops.FlopCount()
        num_checkpointed = self.n_layers - config.skip_last_n_blocks
        if num_checkpointed < 0:
            raise ValueError(
                f"skip_last_n_blocks={config.skip_last_n_blocks} exceeds {self.n_layers} vision layers."
            )
        if not num_checkpointed or not sum(sequence_lengths):
            return flops.FlopCount()
        return num_checkpointed * self.block.recompute_flops_per_batch(
            sequence_lengths, config, precision=precision.without_fp8()
        )


@attrs.define(slots=False)
class VisionTransformerConfig(VisionTransformerConfigBase["VisionTransformer"]):
    type: ClassVar[str] = "Native"

    block: ViTTransformerBlockConfig = attrs.field(
        factory=ViTTransformerBlockConfig,
        converter=attrs.Converter(fill_dense_block_defaults, takes_self=True),  # type: ignore[misc, call-overload]
    )

    def build_module(self) -> "VisionTransformer":
        return VisionTransformer(self)


class VisionTransformer(
    Optimizer2dModule, CPModule, ModuleBase, ModuleWithHFStateDictAdapter
):
    def __init__(
        self,
        config: VisionTransformerConfigBase[Self],
        *,
        cp_enabled: bool = True,
    ):
        super().__init__()
        self.config = config
        self._cp_enabled = cp_enabled

        self.vision_embeddings = config.vision_embeddings.build_module()

        self.blocks = TransformerBlockDict[ViTTransformerBlock]()
        for block_id in range(config.n_layers):
            block = config.block.build_module(block_index=block_id)
            self.blocks[str(block_id)] = block

    @property
    def cp_enabled(self) -> bool:
        return self._cp_enabled

    def disable_cp(self) -> None:
        self._cp_enabled = False

    def warm_up_buffers(self, *, max_position_idx: int | None = None) -> None:
        if max_position_idx is None:
            max_position_idx = self.config.vision_embeddings.num_positions - 1

        for block in self.blocks.values():
            block.warm_up_buffers(max_position_idx=max_position_idx)

    @staticmethod
    @pp_func_factory(physical_resource="GPU", op_name=VLM_CONTIGUOUS_VIEW_TAG)
    def contiguous_view(x: torch.Tensor, dim: int) -> torch.Tensor:
        return x.contiguous().view(-1, dim)

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        pixel_values: Float[
            torch.Tensor,
            "n_patches c {self.vision_embeddings.patch_size} {self.vision_embeddings.patch_size}",
        ],
        visual_patch_image_sizes: Int[torch.Tensor, "n_patches 3"],
        /,
        visual_position_indices: torch.Tensor,
        visual_max_position_idx: int,
        visual_sequence_data: SequenceData,
    ) -> Float[torch.Tensor, "n_patches {self.config.dim}"]:
        x = self.vision_embeddings(
            pixel_values, visual_patch_image_sizes, visual_position_indices
        )
        x = annotate_dynamic_tensor(x, dynamic_group_name="vision_transformer")
        x = self.contiguous_view(x, self.config.dim)
        x = annotate_dynamic_tensor(x, dynamic_group_name="vision_transformer")

        for block in self.blocks.values():
            x = annotate_dynamic_tensor(
                cast(
                    "torch.Tensor",
                    block(
                        x,
                        position_indices=visual_position_indices,
                        max_position_idx=visual_max_position_idx,
                        sequence_data=visual_sequence_data,
                    ),
                ),
                dynamic_group_name="vision_transformer",
            )
        x = self.contiguous_view(x, self.config.dim)
        x = annotate_dynamic_tensor(x, dynamic_group_name="vision_transformer")
        return x

    def interpolate_pos_embeddings(self, image_size: int) -> None:
        self.vision_embeddings.interpolate_2d_pos_embeddings(image_size)

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, torch.Tensor]:
        return {
            **{
                f"vision_embeddings.{fqn}": tensor
                for fqn, tensor in self.vision_embeddings.convert_state_dict_from_hf(
                    {
                        key.removeprefix("embeddings."): value
                        for key, value in state_dict.items()
                        if key.startswith("embeddings.")
                    },
                    hf_format=hf_format,
                ).items()
            },
            **{
                f"blocks.{fqn}": tensor
                for fqn, tensor in self.blocks.convert_state_dict_from_hf(
                    {
                        key.removeprefix("encoder.layers."): value
                        for key, value in state_dict.items()
                        if key.startswith("encoder.layers.")
                    },
                    hf_format=hf_format,
                ).items()
            },
        }

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, torch.Tensor]:
        return {
            **{
                f"embeddings.{fqn}": tensor
                for fqn, tensor in self.vision_embeddings.convert_state_dict_to_hf(
                    {
                        key.removeprefix("vision_embeddings."): value
                        for key, value in state_dict.items()
                        if key.startswith("vision_embeddings.")
                    },
                    hf_format=hf_format,
                ).items()
            },
            **{
                f"encoder.layers.{fqn}": tensor
                for fqn, tensor in self.blocks.convert_state_dict_to_hf(
                    {
                        key.removeprefix("blocks."): value
                        for key, value in state_dict.items()
                        if key.startswith("blocks.")
                    },
                    hf_format=hf_format,
                ).items()
            },
        }

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> Iterable[str]:
        return (
            *(
                f"embeddings.{fqn}"
                for fqn in self.vision_embeddings.hf_fqns(hf_format=hf_format)
            ),
            *(
                f"encoder.layers.{fqn}"
                for fqn in self.blocks.hf_fqns(hf_format=hf_format)
            ),
        )

    def hf_fqn_to_shard_dim_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        return {
            **{
                f"embeddings.{fqn}": dim
                for fqn, dim in self.vision_embeddings.hf_fqn_to_shard_dim_mapping(
                    hf_format=hf_format
                ).items()
            },
            **{
                f"encoder.layers.{fqn}": dim
                for fqn, dim in self.blocks.hf_fqn_to_shard_dim_mapping(
                    hf_format=hf_format
                ).items()
            },
        }

    def apply_cp(
        self,
        config: CPConfig,
        cp_mesh: torch.distributed.device_mesh.DeviceMesh,
        comm_group: torch.distributed.ProcessGroup | None = None,
    ) -> None:
        """Apply context parallelism to the vision transformer.

        The ViT itself registers **no** hooks: the patch sequence is split across
        CP ranks in preprocessing (``VLMBatch.cp_split`` chunks ``images``/
        ``visual_position_indices``/``visual_patch_image_sizes``), so each rank runs
        conv, positional encoding and the transformer blocks on only its 1/CP share
        and returns that share. ``ClassicMultimodalInputEmbedding`` gathers those
        shares before the adapter, reconciling the image-patch CP partition with
        the text-token one.

        Each block that is itself a CPModule (e.g. attention with CP-aware ulysses
        masking) gets ``apply_cp`` called on it — that is what makes full
        intra-image attention correct across the per-rank chunks.

        Vision balancing dispatches whole images instead of CP shards, so it disables
        this propagation and leaves the blocks' attention local to each image owner.
        """
        if not self._cp_enabled:
            return

        for block in self.blocks.values():
            if isinstance(block := unwrap_module(block), CPModule):
                block.apply_cp(config, cp_mesh, comm_group)

    def transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, Optimizer2DParam]:
        result: dict[str, Optimizer2DParam] = {}
        for block_id, block in self.blocks.items():
            prefix = f"blocks.{block_id}."
            block_sd = {
                key.removeprefix(prefix): value
                for key, value in state_dict.items()
                if key.startswith(prefix)
            }
            if block_sd:
                result.update(
                    {
                        f"blocks.{block_id}.{k}": v
                        for k, v in block.transform_2d(block_sd).items()
                    }
                )
        embeddings_prefix = "vision_embeddings."
        embedding_hook = (
            self.vision_embeddings
            if isinstance(self.vision_embeddings, Optimizer2dModule)
            else None
        )
        if embedding_hook is not None:
            embeddings_sd = {
                key.removeprefix(embeddings_prefix): value
                for key, value in state_dict.items()
                if key.startswith(embeddings_prefix)
            }
            result.update(
                {
                    f"{embeddings_prefix}{key}": value
                    for key, value in embedding_hook.transform_2d(embeddings_sd).items()
                }
            )
        for key, value in state_dict.items():
            if not key.startswith("blocks.") and not (
                embedding_hook is not None and key.startswith(embeddings_prefix)
            ):
                result[key] = Optimizer2DParam(value)
        return result

    def reverse_transform_2d(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        result: dict[str, torch.Tensor] = {}
        for block_id, block in self.blocks.items():
            prefix = f"blocks.{block_id}."
            block_sd = {
                key.removeprefix(prefix): value
                for key, value in state_dict.items()
                if key.startswith(prefix)
            }
            if block_sd:
                result.update(
                    {
                        f"blocks.{block_id}.{k}": v
                        for k, v in block.reverse_transform_2d(block_sd).items()
                    }
                )
        embeddings_prefix = "vision_embeddings."
        embedding_hook = (
            self.vision_embeddings
            if isinstance(self.vision_embeddings, Optimizer2dModule)
            else None
        )
        if embedding_hook is not None:
            embeddings_sd = {
                key.removeprefix(embeddings_prefix): value
                for key, value in state_dict.items()
                if key.startswith(embeddings_prefix)
            }
            result.update(
                {
                    f"{embeddings_prefix}{key}": value
                    for key, value in embedding_hook.reverse_transform_2d(
                        embeddings_sd
                    ).items()
                }
            )
        result.update(
            {
                key: value
                for key, value in state_dict.items()
                if not key.startswith("blocks.")
                and not (
                    embedding_hook is not None and key.startswith(embeddings_prefix)
                )
            }
        )
        return result


class Qwen35VisionTransformer(VisionTransformer):
    """Qwen3.5 ViT.

    Differs from the default Siglip-style ViT in the HF naming layout:
        - no ``embeddings.`` / ``encoder.layers.`` wrapping prefixes — keys
          live at the root as ``patch_embed.*``, ``pos_embed.*``,
          ``blocks.{i}.*``;
        - block-level naming differences (handled by Qwen35ViTTransformerBlock);
        - patch embedding is stored as a Conv3d (handled by
          Qwen35VisionEmbeddings).

    Per-layer conversion is delegated: this method only knows about its own
    prefixes and forwards the per-module slice to the relevant sub-module.
    """

    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {
            **{
                f"vision_embeddings.{fqn}": tensor
                for fqn, tensor in self.vision_embeddings.convert_state_dict_from_hf(
                    {
                        fqn: tensor
                        for fqn, tensor in state_dict.items()
                        if (
                            fqn.startswith("patch_embed.")
                            or fqn.startswith("pos_embed.")
                        )
                    },
                    hf_format=hf_format,
                ).items()
            },
            **{
                f"blocks.{fqn}": tensor
                for fqn, tensor in self.blocks.convert_state_dict_from_hf(
                    {
                        fqn.removeprefix("blocks."): tensor
                        for fqn, tensor in state_dict.items()
                        if fqn.startswith("blocks.")
                    },
                    hf_format=hf_format,
                ).items()
            },
        }

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]:
        return {
            **self.vision_embeddings.convert_state_dict_to_hf(
                {
                    fqn.removeprefix("vision_embeddings."): tensor
                    for fqn, tensor in state_dict.items()
                    if fqn.startswith("vision_embeddings.")
                },
                hf_format=hf_format,
            ),
            **{
                f"blocks.{fqn}": tensor
                for fqn, tensor in self.blocks.convert_state_dict_to_hf(
                    {
                        fqn.removeprefix("blocks."): tensor
                        for fqn, tensor in state_dict.items()
                        if fqn.startswith("blocks.")
                    },
                    hf_format=hf_format,
                ).items()
            },
        }

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> Iterable[str]:
        return (
            *self.vision_embeddings.hf_fqns(hf_format=hf_format),
            *(f"blocks.{fqn}" for fqn in self.blocks.hf_fqns(hf_format=hf_format)),
        )

    def hf_fqn_to_shard_dim_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        return {
            **self.vision_embeddings.hf_fqn_to_shard_dim_mapping(hf_format=hf_format),
            **{
                f"blocks.{fqn}": dim
                for fqn, dim in self.blocks.hf_fqn_to_shard_dim_mapping(
                    hf_format=hf_format
                ).items()
            },
        }
