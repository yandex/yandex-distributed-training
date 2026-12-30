import itertools
import math
from functools import lru_cache
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.utils._pytree as pytree
from torch._prims_common import suggest_memory_format
from torch.distributed.device_mesh import DeviceMesh
from ya_fsdp import RaggedShard, RaggedShardDTensor

from ydt_core.fp8.tensor import WEIGHT_QUANT_SIZE, FP8BlockwiseTensor

if TYPE_CHECKING:
    from torch.distributed.tensor._dtensor_spec import DTensorSpec

_ops_to_preserve_subclass = {
    torch.ops.aten.empty_like.default,
    torch.ops.aten.new_zeros.default,
    torch.ops.aten.new_empty.default,
    torch.ops.aten.slice.Tensor,
    torch.ops.aten.copy_.default,
    torch.ops.aten.view.default,
    torch.ops.aten.as_strided.default,
    torch.ops.aten._to_copy.default,
    torch.ops.aten._pin_memory.default,
    torch.ops.aten.split.Tensor,
    torch.ops.aten.clone.default,
}


class WeightWithDynamicFloat8CastTensor(torch.Tensor):
    @staticmethod
    def __new__(
        cls,
        tensor: torch.Tensor,
        block_size: tuple[int, int],
        dtype: torch.dtype,
        precomputed_scale: torch.Tensor | None = None,
        local_precomputed_scale: torch.Tensor | None = None,
    ) -> "WeightWithDynamicFloat8CastTensor":
        return torch.Tensor._make_wrapper_subclass(
            cls,
            tensor.size(),
            strides=tensor.stride(),
            storage_offset=tensor.storage_offset(),
            memory_format=suggest_memory_format(tensor),
            dtype=tensor.dtype,
            layout=tensor.layout,
            device=tensor.device,
            pin_memory=tensor.is_pinned(),
            requires_grad=tensor.requires_grad,
        )

    def __init__(
        self,
        tensor: torch.Tensor,
        block_size: tuple[int, int],
        dtype: torch.dtype,
        precomputed_scale: torch.Tensor | None = None,
        local_precomputed_scale: torch.Tensor | None = None,
    ):
        self._tensor = tensor
        self._block_size = block_size
        self._dtype = dtype
        # for dynamic scaling
        # `precompute_float8_dynamic_scale_for_ya_fsdp` calculates scales
        # for all float8 parameters after optimizer step
        self._precomputed_scale = precomputed_scale
        self._local_precomputed_scale = local_precomputed_scale

    @classmethod
    def __torch_dispatch__(  # type: ignore[override]
        cls, func: Any, types: Any, args: Any, kwargs: Any = None
    ) -> Any:
        if func == torch.ops.aten.detach.default:
            return WeightWithDynamicFloat8CastTensor(
                args[0]._tensor, args[0]._block_size, args[0]._dtype
            )
        block_size_or_none: tuple[int, int] | None = None
        dtype_or_none: torch.dtype | None = None

        def unwrap(t: WeightWithDynamicFloat8CastTensor) -> torch.Tensor:
            nonlocal block_size_or_none
            if block_size_or_none is None:
                block_size_or_none = t._block_size
            else:
                assert t._block_size == block_size_or_none
            nonlocal dtype_or_none
            if dtype_or_none is None:
                dtype_or_none = t._dtype
            else:
                assert t._dtype == dtype_or_none
            return t._tensor

        args, kwargs = pytree.tree_map_only(
            WeightWithDynamicFloat8CastTensor, unwrap, (args, kwargs or {})
        )
        assert block_size_or_none is not None
        block_size = block_size_or_none
        assert dtype_or_none is not None
        dtype = dtype_or_none
        out = func(*args, **kwargs)
        if func not in _ops_to_preserve_subclass:
            return out
        return pytree.tree_map_only(
            torch.Tensor,
            lambda x: WeightWithDynamicFloat8CastTensor(x, block_size, dtype),
            out,
        )

    def __tensor_flatten__(self) -> Any:
        tensors = ["_tensor"]
        if self._precomputed_scale:
            tensors.append("_precomputed_scale")
        if self._local_precomputed_scale:
            tensors.append("_local_precomputed_scale")
        return tensors, {"block_size": self._block_size, "dtype": self._dtype}

    @staticmethod
    def __tensor_unflatten__(
        inner_tensors: Any, flatten_spec: Any, outer_size: Any, outer_stride: Any
    ) -> Any:
        return WeightWithDynamicFloat8CastTensor(
            inner_tensors["_tensor"],
            flatten_spec["block_size"],
            flatten_spec["dtype"],
            getattr(inner_tensors, "_precomputed_scale", None),
            getattr(inner_tensors, "_local_precomputed_scale", None),
        )

    def __repr__(self) -> str:  # type: ignore[override]
        return f"WeightWithDynamicFloat8CastTensor(tensor={self._tensor}, block_size={self._block_size}, dtype={self._dtype})"

    def fsdp_pre_all_gather(
        self, mesh: DeviceMesh
    ) -> tuple[tuple[torch.Tensor], tuple[torch.Tensor]]:
        assert self._local_precomputed_scale is not None
        all_gather_input = (
            self._tensor.view(-1, self._block_size[1])
            # .to(torch.bfloat16)
            .mul(self._local_precomputed_scale.view(-1, 1))
            .view(-1)
            .to(self._dtype)
        )
        assert self._precomputed_scale is not None
        return (all_gather_input,), (self._precomputed_scale,)

    def fsdp_post_all_gather(
        self,
        all_gather_outputs: tuple[torch.Tensor, ...],
        metadata: Any,
        param_dtype: torch.dtype,
        *,
        out: torch.Tensor | None = None,
    ) -> tuple[FP8BlockwiseTensor, tuple[torch.Tensor]]:
        (data,) = all_gather_outputs
        expected_scale_shape = (
            *data.shape[:-2],
            data.shape[-2] // self._block_size[0],
            data.shape[-1] // self._block_size[1],
        )
        if metadata is None:
            # init_unsharded_param runs before any scale has been computed
            scale = data.new_empty(expected_scale_shape, dtype=torch.float32)
            return FP8BlockwiseTensor(
                data=data,
                scale=scale,
                quant_block_size=self._block_size,
                grad_dtype=param_dtype,
            ), (data,)
        assert out is not None and metadata is not None
        (scale,) = metadata
        out = cast("FP8BlockwiseTensor", out)
        out._scale = scale.reciprocal()
        return out, (data,)

    def fsdp_post_fake_all_gather(
        self,
        all_gather_outputs: tuple[torch.Tensor, ...],
        metadata: Any,
        param_dtype: torch.dtype,
        *,
        out: torch.Tensor | None = None,
    ) -> tuple[FP8BlockwiseTensor, tuple[torch.Tensor]]:
        result, tensors = self.fsdp_post_all_gather(
            all_gather_outputs, metadata, param_dtype, out=out
        )
        # FakeFSDP generates signed FP8 values in (-2, 2), unrelated to master shards.
        # A uniform power-of-two scale keeps every synthetic block below 0.02.
        result._scale.fill_(1 / 128)
        return result, tensors


torch.serialization.add_safe_globals([WeightWithDynamicFloat8CastTensor])


def compute_scale_from_amax(
    amax: torch.Tensor, float8_dtype: torch.dtype
) -> torch.Tensor:
    assert amax.dtype == torch.float32
    scale = torch.where(amax == 0, 1.0, torch.finfo(float8_dtype).max / amax)
    torch.clamp_(scale, max=torch.finfo(amax.dtype).max)
    return scale.view(torch.int32).bitwise_and(0xFF800000).view(torch.float32)


def _spec_shape(spec: "DTensorSpec") -> tuple[int, int, int]:
    """The shape of the tensor before fsdp sharding."""
    assert spec.tensor_meta is not None
    ep = 1
    assert spec.mesh.mesh_dim_names is not None
    if "ep" in spec.mesh.mesh_dim_names:
        assert spec.mesh.ndim == 2  # noqa: PLR2004
        ep = spec.mesh["ep"].size()
    shape = spec.tensor_meta.shape
    return (shape[0] // ep, *shape[1:])


@lru_cache(maxsize=1)
def _get_fp8_weights(module: torch.nn.Module) -> list[RaggedShardDTensor]:
    float8_weights: list[RaggedShardDTensor] = [
        p
        for p in module.parameters()
        if isinstance(p, RaggedShardDTensor)
        and isinstance(p._local_tensor, WeightWithDynamicFloat8CastTensor)
    ]
    return float8_weights


@torch.no_grad()
def precompute_float8_dynamic_scale_for_ya_fsdp(
    module: torch.nn.Module, cache_fp8_params: bool = True
) -> None:
    """Caching fp8 params results in lower CPU overhead."""
    assert WEIGHT_QUANT_SIZE[0] == WEIGHT_QUANT_SIZE[1]
    block_size = WEIGHT_QUANT_SIZE[0]
    fp8_weights_getter = (
        _get_fp8_weights if cache_fp8_params else _get_fp8_weights.__wrapped__
    )
    float8_weights = fp8_weights_getter(module)
    if not float8_weights:
        return
    mesh_to_weight_indices = {
        mesh: [
            index
            for index, weight in enumerate(float8_weights)
            if weight._spec.mesh == mesh
        ]
        for mesh in sorted(
            {weight._spec.mesh for weight in float8_weights},
            key=lambda mesh: mesh.mesh_dim_names or (),
        )
    }
    float8_weights = [
        float8_weights[index]
        for index in itertools.chain(*mesh_to_weight_indices.values())
    ]
    local_weights: list[WeightWithDynamicFloat8CastTensor] = [
        cast("WeightWithDynamicFloat8CastTensor", weight._local_tensor)
        for weight in float8_weights
    ]
    dtensor_shapes: list[tuple[int, int, int]] = [
        _spec_shape(weight._spec) for weight in float8_weights
    ]

    num_block_rows_per_global_weight = [
        math.prod(shape) // block_size for shape in dtensor_shapes
    ]
    num_blocks_per_global_weight = [
        num_block_rows // block_size
        for num_block_rows in num_block_rows_per_global_weight
    ]

    num_block_rows_per_local_weight = [
        local_weight.numel() // block_size for local_weight in local_weights
    ]

    local_weight_block_row_amax = [
        local_weight.view(-1, block_size).norm(dim=1, p=math.inf)
        for local_weight in local_weights
    ]

    local_weight_global_block_row_offsets = [
        get_global_offset(fp8_w) // block_size for fp8_w in float8_weights
    ]

    global_block_row_amax_flat = local_weight_block_row_amax[0].new_zeros(
        sum(num_block_rows_per_global_weight)
    )
    global_weight_block_row_amax = global_block_row_amax_flat.split(
        num_block_rows_per_global_weight
    )
    torch._foreach_copy_(
        [
            global_block_row_amax[
                global_block_row_offset : global_block_row_offset + num_block_rows
            ]
            for global_block_row_amax, global_block_row_offset, num_block_rows in zip(
                global_weight_block_row_amax,
                local_weight_global_block_row_offsets,
                num_block_rows_per_local_weight,
                strict=False,
            )
        ],
        local_weight_block_row_amax,
    )
    global_weight_block_amax = [
        global_block_row_amax.view(
            shape[0],
            shape[1] // block_size,
            block_size,
            shape[2] // block_size,
        )
        .amax(dim=2)
        .view(-1)
        for global_block_row_amax, shape in zip(
            global_weight_block_row_amax, dtensor_shapes, strict=False
        )
    ]

    global_block_amax = torch.cat(global_weight_block_amax)
    for mesh, mesh_global_block_amax in zip(
        mesh_to_weight_indices,
        global_block_amax.split(  # type: ignore[no-untyped-call]
            [
                sum(mesh_num_blocks_per_global_weight.tolist())
                for mesh_num_blocks_per_global_weight in torch.tensor(
                    num_blocks_per_global_weight
                ).split(  # type: ignore[no-untyped-call]
                    [
                        len(weight_indices)
                        for weight_indices in mesh_to_weight_indices.values()
                    ]
                )
            ]
        ),
        strict=False,
    ):
        torch.distributed.all_reduce(
            mesh_global_block_amax,
            op=torch.distributed.ReduceOp.MAX,
            group=mesh.get_group(0),
        )
    global_block_scale = compute_scale_from_amax(
        global_block_amax, float8_dtype=local_weights[0]._dtype
    )

    global_weight_block_scale = global_block_scale.split(num_blocks_per_global_weight)  # type: ignore[no-untyped-call]

    global_weight_block_row_scale = [
        block_scale.view(
            shape[0],
            shape[1] // block_size,
            1,
            shape[-1] // block_size,
        )
        .expand(-1, -1, block_size, -1)
        .reshape(-1)
        for block_scale, shape in zip(
            global_weight_block_scale, dtensor_shapes, strict=False
        )
    ]

    local_weight_block_row_scale = [
        global_block_row_scale[
            global_block_row_offset : global_block_row_offset + num_block_rows
        ].clone()
        for global_block_row_scale, global_block_row_offset, num_block_rows in zip(
            global_weight_block_row_scale,
            local_weight_global_block_row_offsets,
            num_block_rows_per_local_weight,
            strict=False,
        )
    ]

    global_weight_block_scale = [
        block_scale.reshape(
            shape[0],
            shape[1] // block_size,
            shape[2] // block_size,
        )
        for block_scale, shape in zip(
            global_weight_block_scale, dtensor_shapes, strict=False
        )
    ]

    if any(local_weight._precomputed_scale is None for local_weight in local_weights):
        for i, local_weight in enumerate(local_weights):
            local_weight._precomputed_scale = global_weight_block_scale[i]
    else:
        torch._foreach_copy_(
            cast(
                "list[torch.Tensor]",
                [local_weight._precomputed_scale for local_weight in local_weights],
            ),
            global_weight_block_scale,
        )
    if any(
        local_weight._local_precomputed_scale is None for local_weight in local_weights
    ):
        for i, local_weight in enumerate(local_weights):
            local_weight._local_precomputed_scale = local_weight_block_row_scale[i]
    else:
        torch._foreach_copy_(
            cast(
                "list[torch.Tensor]",
                [
                    local_weight._local_precomputed_scale
                    for local_weight in local_weights
                ],
            ),
            local_weight_block_row_scale,
        )


def get_global_offset(weight: RaggedShardDTensor) -> int:
    return next(
        p.global_offset for p in weight._spec.placements if isinstance(p, RaggedShard)
    )
