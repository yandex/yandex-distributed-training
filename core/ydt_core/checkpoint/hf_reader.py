import dataclasses
import json
import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import safetensors
import torch
from torch.distributed.checkpoint.hf_storage import HuggingFaceStorageReader
from torch.distributed.checkpoint.metadata import (
    ChunkStorageMetadata,
    Metadata,
    MetadataIndex,
    TensorStorageMetadata,
)
from torch.distributed.checkpoint.planner import ReadItem
from torch.distributed.checkpoint.quantized_hf_storage import (
    QuantizedHuggingFaceStorageReader,
)


class HuggingFaceCheckpointReader(QuantizedHuggingFaceStorageReader):
    """Extend upstream layouts while retaining DCP scheduling and MXFP4 decoding.

    Dense reads and destination copies remain upstream. Local metadata describes
    scalar/per-expert FP8 and packed MXFP4; quantized reads also slice scales,
    without materializing the full scale tensor. No activation quantization is applied
    when initializing a dense training model.
    """

    def read_metadata(self) -> Metadata:
        """Use upstream headers once, then prepare logical shapes and scale pairs.

        Bypass only the quantized metadata pass: released Torch leaves packed
        chunk shapes unchanged, and requires an index even for a single file.
        The ordinary HF reader already supplies file mappings without an index.
        """
        config_path = Path(self.path) / "config.json"
        config = json.loads(config_path.read_text()) if config_path.exists() else {}
        quantization = (
            config.get("quantization_config")
            or (config.get("text_config") or {}).get("quantization_config")
            or {}
        )
        metadata = HuggingFaceStorageReader.read_metadata(self)
        self._weight_scale_mapping.clear()
        self._tensor_full_shapes.clear()
        self._fp8_blocks: dict[str, tuple[int, ...]] = {}
        self._packed_weights: set[str] = set()
        self._weight_map = {
            index.fqn: info.relative_path
            for index, info in metadata.storage_data.items()
        }
        # Only validated quantized weights may enter upstream's dequantization path.
        for name, tensor in metadata.state_dict_metadata.items():
            if isinstance(tensor, TensorStorageMetadata):
                self._prepare_quantized_tensor(name, tensor, metadata, quantization)
        return metadata

    def _prepare_quantized_tensor(  # noqa: PLR0912, PLR0915
        self,
        name: str,
        tensor: TensorStorageMetadata,
        metadata: Metadata,
        quantization: dict[str, Any],
    ) -> None:
        """Validate a quantized layout and expose its dense geometry to DCP.

        Supported pairs (ordinary dense tensors keep their original metadata):
        - FP8 + floating-point scales: scalar, 2D block grid, or [E, 1, 1]
          scales for [E, M, N] experts. Names are <weight>_scale_inv or
          .weight/.scale; scalar/per-expert scales also cover static FP8 exports.
        - Grouped MXFP4: U8 *_blocks [E, M, G, 16] and *_scales [E, M, G].
        - compressed-tensors MXFP4: U8 .weight_packed [M, N/2]
          and .weight_scale [M, N/32], with an explicit MXFP4 format in config.
          Both MXFP4 layouts store scale exponents as U8, not FP8 multipliers.

        FP8 keeps its shape; cached block geometry locates scales for a slice.
        Packed MXFP4 needs a dense shape before planning. Changing size alone
        leaves DCP intersecting requests with packed chunks, silently loading
        only part of a weight; chunks and storage indices must change together.
        Physical shapes remain cached for reading. No payload is read here,
        and parameter names/axis order remain the model adapter's responsibility.
        """
        dtype, shape = tensor.properties.dtype, tensor.size
        fp8 = dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
        if dtype.is_floating_point and torch.finfo(dtype).bits == 8 and not fp8:  # noqa: PLR2004
            raise ValueError(f"Unsupported FP8 dtype for {name}: {dtype}")
        grouped = name.endswith("_blocks")
        packed = name.endswith(".weight_packed") and not dtype.is_floating_point
        if not (fp8 or grouped or packed):
            return
        scale_name = (
            name.removesuffix("_blocks") + "_scales"
            if grouped
            else name.removesuffix(".weight_packed") + ".weight_scale"
            if packed
            else name + "_scale_inv"
        )
        if scale_name not in self._weight_map and name.endswith(".weight"):
            scale_name = name.removesuffix(".weight") + ".scale"
        scale = metadata.state_dict_metadata.get(scale_name)
        if not isinstance(scale, TensorStorageMetadata):
            raise ValueError(f"Missing {'FP8' if fp8 else 'MXFP4'} scale for {name}")
        scale_shape, scale_dtype = scale.size, scale.properties.dtype
        if any(len(t.chunks) != 1 or any(t.chunks[0].offsets) for t in (tensor, scale)):
            raise ValueError(
                f"Quantized tensor must be stored whole in one file: {name}"
            )
        if fp8:
            for field, supported in (
                ("quant_method", ("fp8",)),
                ("fmt", (None, "e4m3", "e5m2")),
                ("scale_fmt", (None, "float", "ue8m0")),
                ("activation_scheme", (None, "static", "dynamic")),
            ):
                if quantization.get(field) not in supported:
                    raise ValueError(
                        f"Unsupported FP8 {field} for {name}: {quantization.get(field)}"
                    )
            # Some exports label F32 multipliers as ue8m0; physical dtype decides
            # whether multiplication is valid, not the config's storage hint.
            if scale_dtype not in (
                torch.float32,
                torch.float16,
                torch.bfloat16,
            ):
                raise ValueError(
                    f"Unsupported FP8 scale dtype for {name}: {scale_dtype}"
                )
            if len(shape) not in (2, 3):
                raise ValueError(f"Unsupported FP8 weight shape for {name}: {shape}")
            if math.prod(scale_shape) == 1:
                geometry = tuple(shape)
            elif len(shape) == 3 and scale_shape == torch.Size([shape[0], 1, 1]):  # noqa: PLR2004
                geometry = (1, shape[1], shape[2])
            elif len(shape) == 2:  # noqa: PLR2004
                # Scale-grid shape alone cannot identify block sizes at the tail.
                blocks = quantization.get("weight_block_size")
                if (
                    not isinstance(blocks, list)
                    or len(blocks) != 2  # noqa: PLR2004
                    or any(type(b) is not int or b <= 0 for b in blocks)
                ):
                    raise ValueError(
                        f"Explicit positive FP8 weight_block_size required for {name}: {blocks}"
                    )
                geometry = tuple(blocks)
                expected = tuple(
                    (n + b - 1) // b for n, b in zip(shape, geometry, strict=True)
                )
                if tuple(scale_shape) != expected:
                    raise ValueError(
                        f"Invalid FP8 scale shape for {name}: {scale_shape}, expected {expected}"
                    )
            else:
                raise ValueError(
                    f"Unsupported FP8 scale shape for {name}: {scale_shape}"
                )
            self._fp8_blocks[name] = geometry
        else:
            if len(shape) != (4 if grouped else 2):
                raise ValueError(f"Unsupported MXFP4 shape for {name}: {shape}")
            if grouped:
                valid = dtype == torch.uint8 and shape[-1] == 16  # noqa: PLR2004
                expected_scale = shape[:-1]
                logical = torch.Size([*shape[:-2], shape[-2] * 32])
            else:
                valid = shape[-1] % 16 == 0
                expected_scale = torch.Size([shape[0], shape[-1] // 16])
                logical = torch.Size([shape[0], shape[-1] * 2])
                if packed:
                    valid &= (
                        dtype == torch.uint8
                        and quantization.get("format") == "mxfp4-pack-quantized"
                    )
            if not valid or scale_shape != expected_scale or scale_dtype != torch.uint8:
                raise ValueError(
                    f"Unsupported MXFP4 layout for {name}: {shape}, {dtype}, scale {scale_shape}, {scale_dtype}"
                )
            old_index = MetadataIndex(name, tensor.chunks[0].offsets)
            offsets = torch.Size([0] * len(logical))
            metadata.storage_data[MetadataIndex(name, offsets)] = (
                metadata.storage_data.pop(old_index)
            )
            tensor.size = logical
            tensor.chunks = [ChunkStorageMetadata(offsets, logical)]
            self._packed_weights.add(name)
        self._weight_scale_mapping[name] = scale_name
        self._tensor_full_shapes[name] = shape
        self._tensor_full_shapes[scale_name] = scale_shape
        tensor.properties.dtype = self.target_dtype

    def _read_quantized_tensor_with_block_alignment(
        self, req: ReadItem, safetensor_file: Any
    ) -> torch.Tensor:
        """Read a weight/scale pair once; rebase sliced scales for upstream MXFP4.

        Only packed columns need group alignment. Prepending a singleton expert
        axis lets the upstream MXFP4 decoder handle packed 2D weights too.
        Zero local offsets prevent it from slicing our
        already-sliced scales a second time. No shared reader state is changed.
        """
        name = req.storage_index.fqn
        scale_name = self._weight_scale_mapping[name]
        weight_slices = tuple(
            slice(o, o + n)
            for o, n in zip(req.storage_offsets, req.lengths, strict=True)
        )
        if name in self._packed_weights:
            start = req.storage_offsets[-1] // 32
            end = (req.storage_offsets[-1] + req.lengths[-1] + 31) // 32
            scale_slices = (*weight_slices[:-1], slice(start, end))
            weight_slices = (
                (*scale_slices, slice(None))
                if name.endswith("_blocks")
                else (*weight_slices[:-1], slice(start * 16, end * 16))
            )
        else:
            geometry = self._fp8_blocks[name]
            scale_shape = self._tensor_full_shapes[scale_name]
            scale_slices = (
                tuple(slice(0, n) for n in scale_shape)
                if math.prod(scale_shape) == 1
                else tuple(
                    slice(o // b, (o + n + b - 1) // b)
                    for o, n, b in zip(
                        req.storage_offsets, req.lengths, geometry, strict=True
                    )
                )
            )
        weight: torch.Tensor = safetensor_file.get_slice(name)[weight_slices]
        source = (
            nullcontext(safetensor_file)
            if self._weight_map[name] == self._weight_map[scale_name]
            else safetensors.safe_open(
                Path(self.path) / self._weight_map[scale_name],
                framework="pt",
                device="cpu",
            )
        )
        with source as scale_file:
            scale: torch.Tensor = scale_file.get_slice(scale_name)[scale_slices]
        if name in self._packed_weights:
            if weight.ndim == 2:  # noqa: PLR2004
                weight = weight.reshape(1, weight.shape[0], -1, 16)
                scale = scale.unsqueeze(0)
            lengths = torch.Size([*weight.shape[:2], req.lengths[-1]])
            result = self._dequantize_tensor_mxfp4(
                weight,
                scale,
                dataclasses.replace(
                    req, storage_offsets=torch.Size([0, 0, 0]), lengths=lengths
                ),
                group_start=0,
                offset_in_first_group=req.storage_offsets[-1] % 32,
            )
            return result if len(req.lengths) == 3 else result.squeeze(0)  # noqa: PLR2004
        scale = scale.float()
        if scale.numel() == 1:
            return weight.float() * scale.reshape(())
        for dim, (offset, length, block) in enumerate(
            zip(req.storage_offsets, req.lengths, geometry, strict=True)
        ):
            indices = torch.arange(offset, offset + length) // block - offset // block
            scale = scale.index_select(dim, indices)
        return weight.float() * scale
