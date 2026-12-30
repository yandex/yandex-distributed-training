from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from torch.utils._pytree import tree_map_only


def _dtensor_fsdp_shard_bounds(dtensor: Tensor) -> tuple[int, int]:
    spec = getattr(dtensor, "_spec", None)
    if spec is None:
        raise TypeError("Expected DTensor with _spec metadata for Muon wrappers.")
    shard = spec.placements[0]
    return int(shard.global_offset), int(shard.local_numel)


class DTensorSlice(torch.Tensor):
    @staticmethod
    def _flatten_local_tensor_source(dtensor: Tensor) -> Tensor:
        local_tensor_source: Tensor = dtensor._local_tensor  # type: ignore[attr-defined]
        if hasattr(local_tensor_source, "_tensor"):
            local_tensor_source = local_tensor_source._tensor
        result: Tensor = local_tensor_source.reshape(-1)
        return result

    @staticmethod
    def __new__(
        cls,
        dtensor: Tensor,
        ep_size: int,
        sp_idx: int,
        expert_shape: tuple[int, int],
        sp_split: list[int],
    ) -> "DTensorSlice":
        expert_numel = expert_shape[0] * expert_shape[1]
        n_experts = sum(sp_split)
        experts_per_ep_split = n_experts // ep_size
        ep_group_idx = dist.get_rank() % ep_size if dist.is_initialized() else 0

        slice_global_start = sum(sp_split[:sp_idx]) * expert_numel
        slice_global_end = sum(sp_split[: sp_idx + 1]) * expert_numel

        fsdp_offset, fsdp_local_numel = _dtensor_fsdp_shard_bounds(dtensor)
        shard_global_start = (
            ep_group_idx * experts_per_ep_split * expert_numel + fsdp_offset
        )
        shard_global_end = shard_global_start + fsdp_local_numel

        local_data_global_start = max(slice_global_start, shard_global_start)
        local_data_global_end = min(slice_global_end, shard_global_end)

        local_data_shard_start = local_data_global_start - shard_global_start
        local_data_shard_end = local_data_global_end - shard_global_start

        is_nonempty = local_data_global_start < local_data_global_end

        local_tensor_source = cls._flatten_local_tensor_source(dtensor)
        if not is_nonempty:
            local_slice = local_tensor_source.narrow(0, 0, 0)
        else:
            local_slice = local_tensor_source.narrow(
                0,
                int(local_data_shard_start),
                int(local_data_shard_end - local_data_shard_start),
            )

        # YaFSDP replaces the parent shard on suspend/resume. This descriptor
        # must not keep the original storage alive between optimizer steps.
        return torch.Tensor._make_wrapper_subclass(
            cls,
            local_slice.shape,
            dtype=local_slice.dtype,
            device=local_slice.device,
            requires_grad=local_slice.requires_grad,
        )

    def __init__(
        self,
        dtensor: Tensor,
        ep_size: int,
        sp_idx: int,
        expert_shape: tuple[int, int],
        sp_split: list[int],
    ) -> None:
        self._dtensor = dtensor
        self.expert_numel = expert_shape[0] * expert_shape[1]
        self.ep_size = ep_size
        self.expert_shape = (sp_split[sp_idx], expert_shape[0], expert_shape[1])

        n_experts = sum(sp_split)
        self.experts_per_ep_split = n_experts // ep_size
        self.ep_group_idx = dist.get_rank() % ep_size if dist.is_initialized() else 0

        self.slice_global_start = sum(sp_split[:sp_idx]) * self.expert_numel
        self.slice_global_end = sum(sp_split[: sp_idx + 1]) * self.expert_numel

        fsdp_offset, fsdp_local_numel = _dtensor_fsdp_shard_bounds(dtensor)
        self.shard_global_start = (
            self.ep_group_idx * self.experts_per_ep_split * self.expert_numel
            + fsdp_offset
        )
        self.shard_global_end = self.shard_global_start + fsdp_local_numel

        self.local_data_global_start = max(
            self.slice_global_start, self.shard_global_start
        )
        self.local_data_global_end = min(self.slice_global_end, self.shard_global_end)
        self.is_nonempty_data = (
            self.local_data_global_start < self.local_data_global_end
        )

        self.local_data_shard_start = (
            self.local_data_global_start - self.shard_global_start
        )
        self.local_data_shard_end = self.local_data_global_end - self.shard_global_start

    def _compute_local_slice(self) -> Tensor:
        local_tensor = self._flatten_local_tensor_source(self._dtensor)
        if not self.is_nonempty_data:
            return local_tensor.narrow(0, 0, 0)
        return local_tensor.narrow(
            0,
            int(self.local_data_shard_start),
            int(self.local_data_shard_end - self.local_data_shard_start),
        )

    @property
    def _local_data_numel(self) -> int:
        if not self.is_nonempty_data:
            return 0
        return self.local_data_shard_end - self.local_data_shard_start

    @property
    def _local_tensor(self) -> Tensor:
        return self._compute_local_slice()

    @property
    def grad(self) -> Tensor | None:
        if self._dtensor.grad is None:
            return None
        local_grad: Tensor = self._dtensor.grad._local_tensor  # type: ignore[attr-defined]
        if hasattr(local_grad, "_tensor"):
            local_grad = local_grad._tensor
        local_grad = local_grad.reshape(-1)
        if not self.is_nonempty_data:
            result: Tensor = local_grad.narrow(0, 0, 0)
            return result
        narrowed: Tensor = local_grad.narrow(
            0,
            int(self.local_data_shard_start),
            int(self.local_data_shard_end - self.local_data_shard_start),
        )
        return narrowed

    @grad.setter
    def grad(self, value: Tensor | None) -> None:
        self._dtensor.grad = value

    @property
    def global_numel(self) -> int:
        return self.expert_shape[0] * self.expert_shape[1] * self.expert_shape[2]

    @classmethod
    def __torch_dispatch__(  # type: ignore[override]
        cls,
        func: Any,
        types: Any,
        args: Any = (),
        kwargs: Any = None,
    ) -> Any:
        args, kwargs = tree_map_only(
            DTensorSlice, lambda view: view._local_tensor, (args, kwargs or {})
        )
        return func(*args, **kwargs)

    def __repr__(self) -> str:  # type: ignore[override]
        return f"DTensorSlice(shape={self.shape}, expert_shape={self.expert_shape})"

    @staticmethod
    def _create_ep_momentum_dtensor(param: Tensor, state: dict[str, Any]) -> Tensor:
        """Build a RaggedShardDTensor momentum buffer for an EP (DTensorSlice) param.

        This ensures DCP can save/load per-rank shards correctly
        (plain tensors would be deduplicated to a single rank).
        """
        from ya_fsdp._tensor import RaggedShard, RaggedShardDTensor  # noqa: PLC0415

        shard_sizes: list[int] = state["shard_sizes"]
        rank = dist.get_rank() if dist.is_initialized() else 0
        local_numel = shard_sizes[rank]
        global_numel = sum(shard_sizes)

        dtensor_spec = param._dtensor._spec  # type: ignore[attr-defined]
        fsdp_mesh = dtensor_spec.mesh
        if fsdp_mesh.ndim > 1:
            fsdp_mesh = fsdp_mesh[fsdp_mesh.mesh_dim_names[0]]

        global_offset = sum(shard_sizes[:rank])
        placement = RaggedShard(
            local_numel=local_numel,
            global_offset=global_offset,
            shard_numels=tuple(shard_sizes),
        )

        local_tensor: Tensor = param._local_tensor  # type: ignore[attr-defined]
        local_zeros = torch.zeros(
            local_numel,
            dtype=local_tensor.dtype,
            device=local_tensor.device,
        )

        spec = DTensorSpec(
            fsdp_mesh,
            (placement,),  # type: ignore[arg-type]
            tensor_meta=TensorMeta(
                shape=torch.Size([global_numel]),
                stride=(1,),
                dtype=local_zeros.dtype,
            ),
        )
        return RaggedShardDTensor(local_zeros, spec, requires_grad=False)
