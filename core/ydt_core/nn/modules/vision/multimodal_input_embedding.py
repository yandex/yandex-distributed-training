import abc
from typing import cast

import torch
from torch.distributed._functional_collectives import (
    all_gather_tensor_autograd,
    wait_tensor,
)
from torch.distributed.device_mesh import DeviceMesh

from ydt_core.data.vlm.batch import VLMBatch
from ydt_core.distributed.context_parallel import CPConfig, CPModule
from ydt_core.distributed.fsdp import DPCPModule
from ydt_core.experimental.distributed.pipeline_parallel.common import (
    VLM_GATHER_VISION_FEATURES_TAG,
    VLM_INJECT_VISION_EMBEDDINGS_TAG,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.pp_module import (
    pp_func_factory,
    pp_module_factory,
)
from ydt_core.experimental.distributed.pipeline_parallel.meta_run.stage_controller import (
    annotate_dynamic_tensor,
    is_pp_meta_run,
)
from ydt_core.experimental.distributed.pipeline_parallel.resources import (
    NETWORK_RESOURCES,
)
from ydt_core.nn.modules import ModuleBase
from ydt_core.nn.modules.vision.adapter import AdapterConfigRegistry
from ydt_core.nn.modules.vision.configs import VisionEncoderConfigRegistry
from ydt_core.nn.modules.vision.dispatcher import VisionDispatcher
from ydt_core.nn.modules.vision.transformer import VisionTransformer

VLM_INPUT_EMBEDDING_TAG = "vlm_input_embedding"
VLM_TRIM_VISION_FEATURES_TAG = "vlm_trim_vision_features"


class MultimodalInputEmbedding(CPModule, ModuleBase, abc.ABC):
    """Build LM input embeddings through a configurable vision strategy."""

    def prepare_text_embeddings(
        self,
        token_embeddings: torch.nn.Embedding,
        input_ids: torch.Tensor,
    ) -> tuple[torch.nn.Embedding | None, torch.Tensor | None]:
        return token_embeddings, None

    def image_dtype_name(
        self,
        vision_encoder: VisionTransformer,
        configured_dtype: torch.dtype | None,
    ) -> str | None:
        return None

    @abc.abstractmethod
    def forward(
        self,
        vision_encoder: VisionTransformer,
        adapter: torch.nn.Module,
        token_embeddings: torch.nn.Embedding | None,
        text_embeddings: torch.Tensor | None,
        batch: VLMBatch,
        image_dtype_name: str | None,
    ) -> torch.Tensor: ...


@pp_module_factory(
    physical_resources=NETWORK_RESOURCES,
    op_name=VLM_GATHER_VISION_FEATURES_TAG,
)
class VisionFeaturesAllGather(CPModule):
    def forward(self, vision_features: torch.Tensor) -> torch.Tensor:
        assert self.cp_comm_group is not None
        gathered = all_gather_tensor_autograd(
            vision_features.contiguous(),
            0,
            self.cp_comm_group,
        )
        if not torch.compiler.is_compiling():
            gathered = wait_tensor(gathered)  # type: ignore[no-untyped-call]
        if gathered.requires_grad:
            # The all-gather backward reduce-scatter requires contiguous gradients.
            gathered.register_hook(lambda grad: grad.contiguous())
        return cast("torch.Tensor", gathered)


class ClassicMultimodalInputEmbedding(MultimodalInputEmbedding):
    """Build embeddings with the original ViT context-parallel path."""

    def __init__(self) -> None:
        super().__init__()
        self.vision_features_all_gather: VisionFeaturesAllGather | None = None

    def apply_cp(
        self,
        config: CPConfig,
        cp_mesh: DeviceMesh,
        comm_group: torch.distributed.ProcessGroup | None = None,
    ) -> None:
        super().apply_cp(config, cp_mesh, comm_group)
        if self.vision_features_all_gather is None:
            self.vision_features_all_gather = VisionFeaturesAllGather()
            self.vision_features_all_gather.apply_cp(config, cp_mesh, comm_group)

    @staticmethod
    @pp_func_factory(physical_resource="GPU", op_name=VLM_TRIM_VISION_FEATURES_TAG)
    def _trim_vision_features(
        vision_features: torch.Tensor,
        vision_pad_amount: int,
    ) -> torch.Tensor:
        if vision_pad_amount > 0:
            return vision_features[:-vision_pad_amount]
        return vision_features

    @staticmethod
    @pp_func_factory(physical_resource="GPU", op_name=VLM_INJECT_VISION_EMBEDDINGS_TAG)
    def _inject_vision_embeddings(
        text_embeddings: torch.Tensor,
        vision_embeddings: torch.Tensor,
        has_images: bool,
        image_token_positions: torch.Tensor | None,
        cp_vision_slices: list[tuple[int, int]] | None = None,
    ) -> torch.Tensor:
        """Inject vision embeddings into their text-token positions."""
        if cp_vision_slices:
            assert len(cp_vision_slices) == 1, (
                f"Each rank may possess only one slice of image tokens, got {cp_vision_slices}"
            )
            start, end = cp_vision_slices[0]
            vision_embeddings = vision_embeddings[start:end]

        if not has_images:
            return text_embeddings + vision_embeddings[:0].sum() * 0

        assert image_token_positions is not None
        assert vision_embeddings.size(0) == image_token_positions.size(0), (
            "Vision embeddings count must match image token positions, got "
            f"{vision_embeddings.size(0)} and expected {image_token_positions.size(0)}"
        )
        return text_embeddings.index_copy(
            0,
            image_token_positions,
            vision_embeddings,
        )

    def forward(
        self,
        vision_encoder: VisionTransformer,
        adapter: torch.nn.Module,
        token_embeddings: torch.nn.Embedding | None,
        text_embeddings: torch.Tensor | None,
        batch: VLMBatch,
        image_dtype_name: str | None,
    ) -> torch.Tensor:
        if token_embeddings is None or text_embeddings is not None:
            raise RuntimeError(
                "Classic vision input requires the token embeddings module"
            )
        assert batch.images is not None
        assert batch.visual_patch_image_sizes is not None
        assert batch.visual_position_indices is not None
        assert batch.visual_sequence_data is not None
        vision_features = vision_encoder(
            batch.images,
            batch.visual_patch_image_sizes,
            visual_position_indices=batch.visual_position_indices,
            visual_max_position_idx=batch.visual_max_position_idx,
            visual_sequence_data=batch.visual_sequence_data,
        )
        if self.cp_comm_group is not None:
            assert self.vision_features_all_gather is not None
            vision_features = self.vision_features_all_gather(vision_features)
        vision_features = self._trim_vision_features(
            vision_features,
            batch.vision_pad_amount,
        )
        vision_embeddings = cast("torch.Tensor", adapter(vision_features))
        vision_embeddings = annotate_dynamic_tensor(
            vision_embeddings, dynamic_group_name="adapter"
        )
        text_embeddings = token_embeddings(batch.input_ids)
        return annotate_dynamic_tensor(
            self._inject_vision_embeddings(
                text_embeddings,
                vision_embeddings,
                batch.has_images,
                batch.image_token_positions,
                cp_vision_slices=batch.cp_vision_slices,
            ),
            dynamic_group_name="language_model",
        )


@pp_module_factory(
    physical_resource="GPU",
    op_name=VLM_INPUT_EMBEDDING_TAG,
)
class BalancedMultimodalInputEmbedding(
    DPCPModule,
    MultimodalInputEmbedding,
):
    """Build embeddings by balancing whole images across compute ranks."""

    def __init__(
        self,
        *,
        vision_encoder_config: VisionEncoderConfigRegistry,
        adapter_config: AdapterConfigRegistry,
    ) -> None:
        super().__init__()
        self._vision_encoder_config = vision_encoder_config
        self._adapter_config = adapter_config
        self.dispatcher = VisionDispatcher(
            spatial_merge_size=adapter_config.spatial_merge_size,
            cost_fn=self._vision_dispatch_cost,
        )

    def _vision_dispatch_cost(self, patch_count: int) -> int:
        return int(
            (
                self._vision_encoder_config.flops_per_batch((patch_count,))
                + self._adapter_config.flops_per_batch(patch_count)
            ).model_total
        )

    def apply_dp_cp(
        self,
        dp_cp_mesh: DeviceMesh,
        comm_group: torch.distributed.ProcessGroup | None = None,
    ) -> None:
        super().apply_dp_cp(dp_cp_mesh, comm_group)
        self.dispatcher.set_compute_mesh(dp_cp_mesh, comm_group)

    def apply_cp(
        self,
        config: CPConfig,
        cp_mesh: DeviceMesh,
        comm_group: torch.distributed.ProcessGroup | None = None,
    ) -> None:
        self.dispatcher.set_cp_mesh(cp_mesh, comm_group)
        super().apply_cp(config, cp_mesh, comm_group)

    def prepare_text_embeddings(
        self,
        token_embeddings: torch.nn.Embedding,
        input_ids: torch.Tensor,
    ) -> tuple[torch.nn.Embedding | None, torch.Tensor | None]:
        if not is_pp_meta_run():
            return super().prepare_text_embeddings(token_embeddings, input_ids)
        return None, token_embeddings(input_ids)

    def image_dtype_name(
        self,
        vision_encoder: VisionTransformer,
        configured_dtype: torch.dtype | None,
    ) -> str:
        image_dtype = (
            configured_dtype
            or vision_encoder.vision_embeddings.patch_embedding.weight.dtype
        )
        return str(image_dtype).removeprefix("torch.")

    def forward(
        self,
        vision_encoder: VisionTransformer,
        adapter: torch.nn.Module,
        token_embeddings: torch.nn.Embedding | None,
        text_embeddings: torch.Tensor | None,
        batch: VLMBatch,
        image_dtype_name: str | None,
    ) -> torch.Tensor:
        """Dispatch, encode, restore, and inject vision embeddings."""
        if image_dtype_name is None:
            raise RuntimeError("Balanced vision input requires an image dtype")
        image_dtype = getattr(torch, image_dtype_name, None)
        if not isinstance(image_dtype, torch.dtype):
            raise TypeError(f"Unknown image dtype name: {image_dtype_name!r}")
        prepared = self.dispatcher.prepare_vision(batch, image_dtype)
        if not is_pp_meta_run():
            # The FLOP counter reads this rank's executed image lengths after backward.
            batch.visual_sequence_data = prepared.sequence_data
        vision_features = vision_encoder(
            prepared.images,
            prepared.patch_image_sizes,
            visual_position_indices=prepared.position_indices,
            visual_max_position_idx=prepared.max_position_idx,
            visual_sequence_data=prepared.sequence_data,
        )
        local_vision_embeddings = cast("torch.Tensor", adapter(vision_features))
        vision_embeddings, vision_dependency = self.dispatcher.restore_vision(
            local_vision_embeddings,
            prepared.restore_plan,
        )
        vision_embeddings = annotate_dynamic_tensor(
            vision_embeddings, dynamic_group_name="restored_vision_embeddings"
        )

        image_token_positions = batch.image_token_positions
        if image_token_positions is None:
            raise ValueError("VLMBatch.image_token_positions must be set")
        if vision_embeddings.size(0) != image_token_positions.size(0):
            raise RuntimeError(
                "Vision embeddings count must match image token positions: "
                f"got {vision_embeddings.size(0)}, "
                f"expected {image_token_positions.size(0)}"
            )

        if text_embeddings is None:
            if token_embeddings is None:
                raise RuntimeError("Token embeddings module must be set")
            text_embeddings = token_embeddings(batch.input_ids)
        elif token_embeddings is not None:
            raise RuntimeError(
                "Token embeddings module and precomputed embeddings are mutually exclusive"
            )
        if image_token_positions.numel() > 0:
            text_embeddings = text_embeddings.index_copy(
                0,
                image_token_positions,
                vision_embeddings,
            )
        return annotate_dynamic_tensor(
            text_embeddings + vision_dependency,
            dynamic_group_name="language_model",
        )
