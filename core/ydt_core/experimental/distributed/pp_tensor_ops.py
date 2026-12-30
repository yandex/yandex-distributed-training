from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from torch.nested._internal.nested_tensor import NestedTensor
from ya_fsdp import RaggedShardDTensor

from ydt_core.experimental.distributed.pipeline_parallel.tensor_ops import (
    DefaultTensorOps,
    TensorOperations,
    TensorOperationsBuilder,
    TensorOps,
    _storage_extent,
    _validate_synthetic_layout,
)
from ydt_core.experimental.distributed.pipeline_parallel.torch_tensor_ops import (
    TorchDTensorOps,
    TorchJaggedTensorOps,
)
from ydt_core.fp8.fsdp_utils import WeightWithDynamicFloat8CastTensor
from ydt_core.fp8.tensor import FP8BlockwiseTensor

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ydt_core.experimental.distributed.pipeline_parallel.meta_run.materialization import (
        AnalysisState,
    )


def _release_reference(tensor: torch.Tensor) -> torch.Tensor:
    return torch.empty(0, dtype=tensor.dtype, device=tensor.device)


class YDTFP8TensorOps:
    def _fp8(self, tensor: torch.Tensor) -> FP8BlockwiseTensor:
        if not isinstance(tensor, FP8BlockwiseTensor):
            raise TypeError(f"Expected FP8BlockwiseTensor, got {type(tensor)!r}")
        if (
            tensor._data.dtype != torch.float8_e4m3fn
            or tensor._scale.dtype != torch.float32
        ):
            raise ValueError("Invalid FP8 payload/scale dtype")
        return tensor

    def storage(self, tensor: torch.Tensor) -> torch.UntypedStorage:
        return self._fp8(tensor)._data.untyped_storage()

    def analysis_payload(self, tensor: torch.Tensor) -> torch.Tensor:
        return self._fp8(tensor)

    def materialize_aliases(
        self, tensors: Sequence[torch.Tensor], *, device: torch.device
    ) -> None:
        representative = cast("FP8BlockwiseTensor", tensors[0])
        payload = representative._data
        transposed: list[bool] = []
        for alias in tensors:
            alias = cast("FP8BlockwiseTensor", alias)
            if alias._quant_block_size != representative._quant_block_size:
                raise ValueError(
                    "Shared FP8 payload has incompatible quantization blocks"
                )
            same = (
                alias._data.shape,
                alias._data.stride(),
                alias._data.storage_offset(),
            ) == (payload.shape, payload.stride(), payload.storage_offset())
            transpose = representative._quant_block_size[
                0
            ] == representative._quant_block_size[1] and (
                alias._data.shape,
                alias._data.stride(),
                alias._data.storage_offset(),
            ) == (
                (*payload.shape[:-2], payload.shape[-1], payload.shape[-2]),
                (*payload.stride()[:-2], payload.stride()[-1], payload.stride()[-2]),
                payload.storage_offset(),
            )
            if not same and not transpose:
                raise ValueError("Unsupported shared FP8 payload view")
            transposed.append(not same)
        result = self.materialize(tensors[0], device=device)
        generated = cast("FP8BlockwiseTensor", result)
        for alias, transpose in zip(tensors, transposed, strict=True):
            cast("FP8BlockwiseTensor", alias)._scale = (
                generated._scale.transpose(-1, -2) if transpose else generated._scale
            )

    def drop(self, tensor: torch.Tensor) -> None:
        fp8 = self._fp8(tensor)
        fp8._data = _release_reference(fp8._data)
        fp8._scale = _release_reference(fp8._scale)

    def materialize(
        self, tensor: torch.Tensor, *, device: torch.device
    ) -> torch.Tensor:
        fp8 = self._fp8(tensor)
        payload, scale = fp8._data, fp8._scale
        if payload.ndim < len(fp8._quant_block_size):
            raise ValueError("Dropped FP8 tensor has no analysis payload descriptor")
        blocks = fp8._quant_block_size
        scale_shape = (
            *payload.shape[:-2],
            *(
                (size + block - 1) // block
                for size, block in zip(payload.shape[-2:], blocks, strict=True)
            ),
        )
        if not payload.is_meta and (
            payload.numel() == 0 or payload.untyped_storage().nbytes()
        ):
            DefaultTensorOps().materialize(payload, device=device)
            if (
                scale.is_meta
                or scale.device != payload.device
                or tuple(scale.shape) != scale_shape
            ):
                raise ValueError(
                    "Resident FP8 payload has missing or incompatible scales"
                )
            if (
                scale.untyped_storage().nbytes()
                < _storage_extent(scale) * scale.element_size()
            ):
                raise ValueError("Resident FP8 scales have no backing storage")
            return tensor
        _validate_synthetic_layout(payload)
        if not payload.is_meta and payload.device != torch.device(device):
            if not (
                torch.device(device).type == "cuda"
                and torch.device(device).index is None
                and payload.device.index == torch.cuda.current_device()
            ):
                raise ValueError("Empty FP8 payload is on the wrong device")
        synthetic = torch.randn(
            payload.shape, dtype=fp8._grad_dtype or torch.float32, device=device
        )
        generated = FP8BlockwiseTensor.from_float(synthetic, quant_block_size=blocks)
        if payload.is_meta:
            backing = torch.empty(
                _storage_extent(payload), dtype=payload.dtype, device=device
            )
            result_payload = backing.as_strided(
                payload.shape, payload.stride(), payload.storage_offset()
            )
            result_payload.copy_(generated._data)
            return FP8BlockwiseTensor(
                result_payload,
                generated._scale,
                quant_block_size=blocks,
                grad_dtype=fp8._grad_dtype,
            ).requires_grad_(fp8.requires_grad)
        storage = payload.untyped_storage()
        try:
            storage.resize_(_storage_extent(payload) * payload.element_size())
            payload.copy_(generated._data)
        except BaseException as error:
            try:
                storage.resize_(0)
            except BaseException as cleanup_error:
                error.add_note(f"FP8 cleanup failed: {cleanup_error}")
            raise
        fp8._scale = generated._scale
        return fp8

    def dematerialize(self, tensor: torch.Tensor) -> None:
        payload = self._fp8(tensor)._data
        if not payload.is_meta:
            payload.untyped_storage().resize_(0)


class YDTDynamicCastWeightOps:
    def _weight(self, tensor: torch.Tensor) -> WeightWithDynamicFloat8CastTensor:
        if not isinstance(tensor, WeightWithDynamicFloat8CastTensor):
            raise TypeError(f"Expected dynamic-cast weight, got {type(tensor)!r}")
        return tensor

    def storage(self, tensor: torch.Tensor) -> torch.UntypedStorage:
        return DefaultTensorOps().storage(self._weight(tensor)._tensor)

    def analysis_payload(self, tensor: torch.Tensor) -> torch.Tensor:
        return self._weight(tensor)

    def materialize_aliases(
        self, tensors: Sequence[torch.Tensor], *, device: torch.device
    ) -> None:
        if len(tensors) == 1:
            self.materialize(tensors[0], device=device)
            return
        raise ValueError(
            "Distinct shared synthetic dynamic-cast weights are not supported"
        )

    def drop(self, tensor: torch.Tensor) -> None:
        weight = self._weight(tensor)
        weight._tensor = _release_reference(weight._tensor)
        weight._precomputed_scale = None
        weight._local_precomputed_scale = None

    def materialize(
        self, tensor: torch.Tensor, *, device: torch.device
    ) -> torch.Tensor:
        weight = self._weight(tensor)
        result = DefaultTensorOps().materialize(weight._tensor, device=device)
        if result is weight._tensor:
            return tensor
        return WeightWithDynamicFloat8CastTensor(
            result,
            weight._block_size,
            weight._dtype,
            weight._precomputed_scale,
            weight._local_precomputed_scale,
        ).requires_grad_(tensor.requires_grad)

    def dematerialize(self, tensor: torch.Tensor) -> None:
        DefaultTensorOps().dematerialize(self._weight(tensor)._tensor)


class YDTRaggedShardTensorOps(TorchDTensorOps):
    def _local(self, tensor: torch.Tensor) -> torch.Tensor:
        if not isinstance(tensor, RaggedShardDTensor):
            raise TypeError(f"Expected RaggedShardDTensor, got {type(tensor)!r}")
        return tensor._local_tensor

    def materialize(
        self, tensor: torch.Tensor, *, device: torch.device
    ) -> torch.Tensor:
        local = self._local(tensor)
        result = self._local_operations.resolve(local).materialize(local, device=device)
        if result is local:
            return tensor
        return RaggedShardDTensor(
            result,
            cast("RaggedShardDTensor", tensor)._spec,
            requires_grad=tensor.requires_grad,
        )


def build_ydt_tensor_operations() -> TensorOperations:
    """Build a fresh immutable integration table without import-time registration."""
    ordinary = DefaultTensorOps()
    fp8 = YDTFP8TensorOps()
    dynamic = YDTDynamicCastWeightOps()
    local_handlers: dict[type[torch.Tensor], TensorOps] = {
        torch.Tensor: ordinary,
        torch.nn.Parameter: ordinary,
        FP8BlockwiseTensor: fp8,
        WeightWithDynamicFloat8CastTensor: dynamic,
    }
    builder = TensorOperationsBuilder()
    builder.register(FP8BlockwiseTensor, fp8)
    builder.register(WeightWithDynamicFloat8CastTensor, dynamic)
    builder.register(DTensor, TorchDTensorOps(local_handlers=local_handlers))
    builder.register(
        RaggedShardDTensor, YDTRaggedShardTensorOps(local_handlers=local_handlers)
    )
    builder.register(NestedTensor, TorchJaggedTensorOps())
    return builder.build()


def materialize_analysis_parameter(
    tensor: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    fp8_enabled: bool,
    operations: TensorOperations,
) -> torch.Tensor:
    """Return a materialized parameter in the analysis dtype and FP8 representation.

    Preserve distributed wrappers; synthesize values for meta tensors.
    """
    if isinstance(tensor, (DTensor, RaggedShardDTensor)):
        local = materialize_analysis_parameter(
            tensor._local_tensor,
            device=device,
            dtype=dtype,
            fp8_enabled=fp8_enabled,
            operations=operations,
        )
        spec = DTensorSpec(
            tensor._spec.mesh,
            tensor._spec.placements,
            tensor_meta=TensorMeta(tensor.shape, tensor.stride(), local.dtype),
        )
        return type(tensor)(local, spec, requires_grad=tensor.requires_grad)
    if isinstance(tensor, WeightWithDynamicFloat8CastTensor):
        local = tensor._tensor.to(dtype=dtype)
        local = operations.resolve(local).materialize(local, device=device)
        if fp8_enabled:
            return cast(
                "torch.Tensor",
                FP8BlockwiseTensor.from_float(
                    local, quant_block_size=tensor._block_size
                ),
            ).requires_grad_(tensor.requires_grad)
        return local.requires_grad_(tensor.requires_grad)
    if not isinstance(tensor, FP8BlockwiseTensor):
        tensor = tensor.to(dtype=dtype)
    return operations.resolve(tensor).materialize(tensor, device=device)


def prepare_model_parameters_for_analysis(
    model: torch.nn.Module,
    *,
    device: torch.device,
    dtype: torch.dtype,
    fp8_enabled: bool,
    state: AnalysisState,
) -> None:
    """Move meta device parameters to cuda device, preserving parameter identity.

    Storage is dropped at the end for later materialization during model tracing.
    """
    state.track_tensor_aliases(model)
    for parameter in model.parameters():
        storage = state.operations.resolve(parameter).storage(parameter)
        if storage.device.type != "meta":
            state.operations.resolve(parameter).materialize(parameter, device=device)
            state.protect(parameter)
            continue
        replacement = materialize_analysis_parameter(
            parameter,
            device=device,
            dtype=dtype,
            fp8_enabled=fp8_enabled,
            operations=state.operations,
        )
        replacement = torch.nn.Parameter(
            replacement, requires_grad=parameter.requires_grad
        )
        state.forget(parameter)
        torch.utils.swap_tensors(parameter, replacement)  # type: ignore[no-untyped-call]
        state.operations.resolve(parameter).dematerialize(parameter)
    state.track_tensor_aliases(model)
