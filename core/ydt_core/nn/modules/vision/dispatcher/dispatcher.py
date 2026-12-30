from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple, cast

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn

from ydt_core.data.batch import SequenceData
from ydt_core.data.vlm.patches import PatchSplitter

from .balancer import (
    GreedyVisionBalancer,
    VisionTask,
)
from .routing import (
    Grid,
    Owner,
    VisionDispatchPlan,
    build_dispatch_plan,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch.distributed.device_mesh import DeviceMesh

    from ydt_core.data.vlm.batch import VLMBatch

_IMAGE_GRID_RANK = 2
_IMAGE_GRID_WIDTH = 3


@dataclass(frozen=True, slots=True)
class DispatchContext:
    world_size: int
    rank: int
    group: dist.ProcessGroup | None
    global_ranks: list[int]
    source_rank: int
    cp_rank: int


@dataclass(frozen=True, slots=True)
class GlobalVisionMetadata:
    owners: list[Owner]
    grids: list[tuple[int, int, int, int]]
    rank_to_node: list[int]


@dataclass(frozen=True, slots=True)
class VisionRestorePlan:
    dispatch_plan: VisionDispatchPlan | None
    expected_embedding_count: int


class PreparedVision(NamedTuple):
    images: torch.Tensor
    patch_image_sizes: torch.Tensor
    position_indices: torch.Tensor
    max_position_idx: int
    sequence_data: SequenceData
    restore_plan: VisionRestorePlan


class VisionDispatcher:
    """Balance whole images and restore their embeddings to text owners."""

    def __init__(
        self,
        *,
        spatial_merge_size: int,
        cost_fn: Callable[[int], int],
        balancer: Callable[[Sequence[VisionTask], Sequence[int]], list[int]]
        | None = None,
    ) -> None:
        self.spatial_merge_size = spatial_merge_size
        self.cost_fn = cost_fn
        self.balancer = balancer if balancer is not None else GreedyVisionBalancer()

        self._compute_mesh: DeviceMesh | None = None
        self._compute_group: dist.ProcessGroup | None = None
        self._cp_mesh: DeviceMesh | None = None
        self._cp_group: dist.ProcessGroup | None = None

    def set_compute_mesh(
        self,
        mesh: DeviceMesh,
        group: dist.ProcessGroup | None = None,
    ) -> None:
        self._compute_mesh = mesh
        self._compute_group = group if group is not None else mesh.get_group()

    def set_cp_mesh(
        self,
        mesh: DeviceMesh,
        group: dist.ProcessGroup | None = None,
    ) -> None:
        self._cp_mesh = mesh
        self._cp_group = group if group is not None else mesh.get_group()
        if self._compute_mesh is None:
            self.set_compute_mesh(mesh, group)

    def prepare_vision(
        self,
        batch: VLMBatch,
        image_dtype: torch.dtype,
    ) -> PreparedVision:
        """Balance and exchange images, then build the ViT inputs."""
        if not isinstance(image_dtype, torch.dtype):
            raise TypeError(f"image_dtype must be a torch.dtype, got {image_dtype!r}")

        context = self._resolve_context()
        validated_batch: tuple[torch.Tensor, torch.Tensor, int] | None = None
        validation_error: str | None = None
        try:
            validated_batch = self._validate_batch(batch)
        except ValueError as error:
            validation_error = str(error)
        if context.world_size == 1 and validation_error is not None:
            raise ValueError(validation_error)

        if validated_batch is not None:
            source_images, image_grid_thw, needed_count = validated_batch
        else:
            source_images = batch.input_ids.new_empty(0)
            image_grid_thw = torch.empty(
                0,
                _IMAGE_GRID_WIDTH,
                dtype=torch.int64,
                device="cpu",
            )
            needed_count = 0

        if context.world_size == 1 and image_grid_thw.numel() > 0:
            encoder_inputs = self._build_encoder_inputs(
                source_images.to(dtype=image_dtype),
                [cast("Grid", tuple(row.tolist())) for row in image_grid_thw],
            )
            return PreparedVision(
                *encoder_inputs,
                VisionRestorePlan(
                    dispatch_plan=None,
                    expected_embedding_count=needed_count,
                ),
            )

        metadata = self._collect_global_metadata(
            image_grid_thw,
            needed_count,
            batch.input_ids.device,
            context,
            validation_error,
        )
        if validated_batch is None:
            raise RuntimeError("Batch validation failed without a validation error")
        dispatch_plan = build_dispatch_plan(
            metadata.grids,
            metadata.owners,
            metadata.rank_to_node,
            merge_size=self.spatial_merge_size,
            cost_fn=self.cost_fn,
            balancer=self.balancer,
            rank=context.rank,
        )
        local_images, pending_images = self._dispatch_images(
            source_images, dispatch_plan, context, image_dtype
        )
        encoder_inputs = self._build_encoder_inputs(
            local_images,
            dispatch_plan.local_grids,
            pending_images=pending_images,
        )
        return PreparedVision(
            *encoder_inputs,
            VisionRestorePlan(
                dispatch_plan=dispatch_plan,
                expected_embedding_count=dispatch_plan.expected_embedding_count,
            ),
        )

    def restore_vision(
        self,
        local_embeddings: torch.Tensor,
        plan: VisionRestorePlan,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Restore embeddings to text ownership after the adapter stage."""
        if local_embeddings.size(0) != plan.expected_embedding_count:
            raise RuntimeError(
                "Vision adapter output size does not match dispatched images: "
                f"got {local_embeddings.size(0)}, "
                f"expected {plan.expected_embedding_count}"
            )
        if plan.dispatch_plan is None:
            return local_embeddings, local_embeddings.sum() * 0
        context = self._resolve_context()
        return self._exchange_and_restore_embeddings(
            local_embeddings,
            plan.dispatch_plan,
            context.group,
        )

    def _validate_batch(
        self,
        batch: VLMBatch,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        if batch.images is None:
            raise ValueError("VLMBatch.images must be set before vision dispatch")
        if batch.image_grid_thw is None:
            raise ValueError(
                "VLMBatch.image_grid_thw must be set before vision dispatch"
            )
        image_grid_thw = batch.image_grid_thw
        if (
            image_grid_thw.ndim != _IMAGE_GRID_RANK
            or image_grid_thw.size(1) != _IMAGE_GRID_WIDTH
        ):
            raise ValueError(
                "VLMBatch.image_grid_thw must have shape [num_images, 3], got "
                f"{tuple(image_grid_thw.shape)}"
            )
        try:
            torch.iinfo(image_grid_thw.dtype)
        except TypeError:
            raise ValueError(
                "VLMBatch.image_grid_thw must use an integer dtype, got "
                f"{image_grid_thw.dtype}"
            ) from None
        grid_rows = [
            tuple(int(dimension) for dimension in row)
            for row in image_grid_thw.tolist()
        ]
        for grid in grid_rows:
            _, height, width = grid
            if any(dimension <= 0 for dimension in grid):
                raise ValueError(
                    "VLMBatch.image_grid_thw values must be strictly positive, "
                    f"got {grid}"
                )
            if height % self.spatial_merge_size != 0:
                raise ValueError(
                    "Image grid height must be divisible by spatial merge size, "
                    f"got grid={grid}, merge_size={self.spatial_merge_size}"
                )
            if width % self.spatial_merge_size != 0:
                raise ValueError(
                    "Image grid width must be divisible by spatial merge size, "
                    f"got grid={grid}, merge_size={self.spatial_merge_size}"
                )
        expected_patch_count = sum(
            temporal * height * width for temporal, height, width in grid_rows
        )
        actual_patch_count = batch.images.size(0)
        if actual_patch_count != expected_patch_count:
            raise ValueError(
                "VLMBatch image patch count does not match image_grid_thw: "
                f"got {actual_patch_count} patches, expected {expected_patch_count}"
            )
        needed_count = (
            batch.image_token_positions.numel()
            if batch.image_token_positions is not None
            else 0
        )
        return batch.images, image_grid_thw, needed_count

    def _collect_global_metadata(
        self,
        image_grid_thw: torch.Tensor,
        needed_count: int,
        device: torch.device,
        context: DispatchContext,
        validation_error: str | None,
    ) -> GlobalVisionMetadata:
        # The first row describes the local text owner. Remaining rows describe
        # images physically present on this rank.
        local_metadata = torch.zeros(
            image_grid_thw.size(0) + 1,
            4,
            dtype=torch.int64,
            device=image_grid_thw.device,
        )
        local_metadata[0] = torch.tensor(
            [
                context.source_rank,
                context.cp_rank,
                needed_count,
                validation_error is not None,
            ],
            dtype=torch.int64,
            device=image_grid_thw.device,
        )
        local_metadata[1:, 1:] = image_grid_thw

        metadata_by_rank, metadata_sizes = self._all_gather_rows(
            local_metadata,
            device,
            context.world_size,
            context.group,
        )
        invalid_ranks = metadata_by_rank[:, 0, 3].nonzero(as_tuple=True)[0].tolist()
        if invalid_ranks:
            message = f"Invalid vision batch metadata on compute ranks {invalid_ranks}"
            if validation_error is not None:
                message = f"{message}: {validation_error}"
            raise ValueError(message)
        owners, grids = self._unpack_metadata(metadata_by_rank, metadata_sizes)
        return GlobalVisionMetadata(
            owners=owners,
            grids=grids,
            rank_to_node=self._infer_rank_to_node(context.global_ranks),
        )

    @staticmethod
    def _unpack_metadata(
        metadata_by_rank: torch.Tensor,
        metadata_sizes: torch.Tensor,
    ) -> tuple[list[Owner], list[tuple[int, int, int, int]]]:
        owners = [
            Owner(source, cp_rank, count)
            for source, cp_rank, count in metadata_by_rank[:, 0, :3].tolist()
        ]

        image_counts = metadata_sizes - 1
        # Drop padding in one operation and prepend the rank that owns each image.
        metadata_device = metadata_by_rank.device
        image_mask = torch.arange(
            metadata_by_rank.size(1) - 1,
            device=metadata_device,
        ).unsqueeze(0) < image_counts.unsqueeze(1)
        image_grids = metadata_by_rank[:, 1:, 1:][image_mask]
        image_sources = torch.arange(
            metadata_by_rank.size(0),
            device=metadata_device,
        ).repeat_interleave(image_counts)
        packed_grids = torch.cat([image_sources.unsqueeze(1), image_grids], dim=1)
        grids = [
            cast("tuple[int, int, int, int]", tuple(row))
            for row in packed_grids.tolist()
        ]
        return owners, grids

    def _dispatch_images(
        self,
        source_images: torch.Tensor,
        plan: VisionDispatchPlan,
        context: DispatchContext,
        image_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.distributed.Work | None]:
        dummy_patch_count = self.spatial_merge_size**2
        source_images = source_images.to(dtype=image_dtype)
        dummy = source_images.new_zeros(
            dummy_patch_count,
            *source_images.shape[1:],
        )
        send_images = torch.cat(
            [
                dummy if span is None else source_images[span[0] : span[0] + span[1]]
                for span in plan.image_send_spans
            ]
        ).contiguous()
        if not plan.images_need_exchange:
            return send_images, None
        if context.group is None:
            raise RuntimeError("Image redistribution requires a process group")

        local_images = send_images.new_empty(
            sum(plan.image_output_splits), *send_images.shape[1:]
        )
        image_work = dist.all_to_all_single(
            local_images,
            send_images,
            output_split_sizes=list(plan.image_output_splits),
            input_split_sizes=list(plan.image_input_splits),
            group=context.group,
            async_op=True,
        )
        if image_work is None:
            raise RuntimeError("Asynchronous image all-to-all returned no work")
        return local_images, image_work

    def _build_encoder_inputs(
        self,
        images: torch.Tensor,
        grids: Sequence[Grid],
        *,
        pending_images: torch.distributed.Work | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
        SequenceData,
    ]:
        # These tensors feed Python-side routing and PatchSplitter, so keep them
        # on CPU even when PP executes this stage under a CUDA default device.
        grid_tensor = torch.tensor(grids, dtype=torch.long, device="cpu")
        lengths = [t * height * width for t, height, width in grids]
        max_position_idx = max(
            self.spatial_merge_size - 1,
            *(max(height - 1, width - 1) for _, height, width in grids),
        )
        lengths_tensor = torch.tensor(lengths, dtype=torch.long, device="cpu")
        patch_image_sizes = grid_tensor.repeat_interleave(lengths_tensor, dim=0)
        with torch.device("cpu"):
            position_indices = PatchSplitter(
                patch_size=images.size(-1),
                merge_size=self.spatial_merge_size,
            ).into_positions(grid_tensor)
        sequence_data = SequenceData.from_lengths(lengths_tensor.to(torch.int32))
        patch_image_sizes = patch_image_sizes.to(images.device)
        position_indices = position_indices.to(images.device)
        sequence_data = sequence_data.to(images.device)
        if pending_images is not None:
            pending_images.wait()
        return (
            images,
            patch_image_sizes,
            position_indices,
            max_position_idx,
            sequence_data,
        )

    @staticmethod
    def _exchange_and_restore_embeddings(
        local_embeddings: torch.Tensor,
        plan: VisionDispatchPlan,
        group: dist.ProcessGroup | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        received = VisionDispatcher._exchange_embeddings(
            local_embeddings,
            plan,
            group,
        )
        return VisionDispatcher._restore_received_embeddings(
            received,
            plan,
        )

    @staticmethod
    def _exchange_embeddings(
        local_embeddings: torch.Tensor,
        plan: VisionDispatchPlan,
        group: dist.ProcessGroup | None,
    ) -> torch.Tensor:
        send_embeddings = torch.cat(
            [
                local_embeddings[start : start + size]
                for start, size in plan.embedding_send_spans
            ]
        ).contiguous()
        if not plan.embeddings_need_exchange:
            received = send_embeddings
        else:
            if group is None:
                raise RuntimeError("Embedding exchange requires a process group")
            received = dist_nn.all_to_all_single(  # type: ignore[no-untyped-call]
                local_embeddings.new_empty(
                    sum(plan.embedding_output_splits), *local_embeddings.shape[1:]
                ),
                send_embeddings,
                output_split_sizes=list(plan.embedding_output_splits),
                input_split_sizes=list(plan.embedding_input_splits),
                group=group,
            )
            received = cast("torch.Tensor", received)
            if received.requires_grad:
                received.register_hook(  # type: ignore[no-untyped-call]
                    lambda grad: grad.contiguous()
                )
        return received

    @staticmethod
    def _restore_received_embeddings(
        received: torch.Tensor,
        plan: VisionDispatchPlan,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not plan.restore_spans:
            embeddings = received[:0]
        elif len(plan.restore_spans) == 1:
            start, size = plan.restore_spans[0]
            embeddings = received[start : start + size]
        else:
            embeddings = torch.cat(
                [received[start : start + size] for start, size in plan.restore_spans]
            )
        sentinel_start, sentinel_size = plan.sentinel_span
        dependency = received[sentinel_start : sentinel_start + sentinel_size].sum() * 0
        return embeddings, dependency

    @staticmethod
    def _all_gather_rows(
        rows: torch.Tensor,
        device: torch.device,
        world_size: int,
        group: dist.ProcessGroup | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if world_size == 1:
            return rows.unsqueeze(0).cpu(), torch.tensor(
                [rows.size(0)], dtype=torch.int64, device="cpu"
            )
        if group is None:
            raise RuntimeError("Metadata exchange requires a process group")
        rows = rows.to(device)

        local_size = torch.tensor([rows.size(0)], dtype=torch.int64, device=device)
        sizes = local_size.new_empty(world_size)
        dist.all_gather_into_tensor(sizes, local_size, group=group)
        sizes_cpu = sizes.cpu()
        max_size = int(sizes_cpu.max())
        if rows.size(0) < max_size:
            rows = torch.cat(
                [rows, rows.new_zeros(max_size - rows.size(0), rows.size(1))]
            )
        gathered = rows.new_empty(world_size * max_size, rows.size(1))
        dist.all_gather_into_tensor(gathered, rows.contiguous(), group=group)
        gathered_cpu = gathered.view(world_size, max_size, rows.size(1)).cpu()
        return gathered_cpu, sizes_cpu

    def _resolve_context(self) -> DispatchContext:
        compute_mesh = self._compute_mesh
        if compute_mesh is None:
            global_rank = dist.get_rank() if dist.is_initialized() else 0
            global_ranks = [global_rank]
            rank = 0
            group = None
        else:
            group = (
                self._compute_group
                if self._compute_group is not None
                else compute_mesh.get_group()
            )
            global_ranks = dist.get_process_group_ranks(group)
            rank = compute_mesh.get_local_rank()
        source_rank, cp_rank = self._batch_source(global_ranks)
        return DispatchContext(
            world_size=len(global_ranks),
            rank=rank,
            group=group,
            global_ranks=global_ranks,
            source_rank=source_rank,
            cp_rank=cp_rank,
        )

    def _batch_source(
        self,
        compute_global_ranks: list[int],
    ) -> tuple[int, int]:
        compute_mesh = self._compute_mesh
        cp_mesh = self._cp_mesh
        if cp_mesh is None:
            rank = 0 if compute_mesh is None else compute_mesh.get_local_rank()
            return rank, 0
        cp_group = self._cp_group if self._cp_group is not None else cp_mesh.get_group()
        cp_global_ranks = dist.get_process_group_ranks(cp_group)
        return compute_global_ranks.index(cp_global_ranks[0]), cp_mesh.get_local_rank()

    @staticmethod
    def _infer_rank_to_node(global_ranks: Sequence[int]) -> list[int]:
        """Infer node locality from torchrun's contiguous global-rank layout."""
        default_local_world_size = max(global_ranks, default=0) + 1
        local_world_size = int(
            os.environ.get("LOCAL_WORLD_SIZE", default_local_world_size)
        )
        if local_world_size < 1:
            raise ValueError(
                f"LOCAL_WORLD_SIZE must be positive, got {local_world_size}"
            )
        return [global_rank // local_world_size for global_rank in global_ranks]
