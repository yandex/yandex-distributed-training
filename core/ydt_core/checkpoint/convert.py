import contextlib
import functools
import json
import logging
import operator
import os
import pathlib
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import timedelta
from functools import partial
from typing import Annotated, Any, ClassVar, Literal, Protocol, cast, overload

import attrs
import torch
import torch.distributed.checkpoint as dcp
import torch.nn as nn
import tyro
from torch.distributed.checkpoint._hf_utils import _gen_file_name, _metadata_fn
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
from torch.distributed.checkpoint.filesystem import (
    FileSystemReader,
)
from torch.distributed.checkpoint.filesystem import (
    _metadata_fn as _dcp_metadata_fn,
)
from torch.distributed.checkpoint.hf_storage import (
    HuggingFaceStorageReader,
    HuggingFaceStorageWriter,
)
from torch.distributed.checkpoint.metadata import Metadata, TensorStorageMetadata
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

from ydt_core.adapters import (
    ModelWithCanonicalStateDictAdapter,
    ModelWithHFStateDictAdapter,
    ModelWithModuleFqnToIndexMapping,
)
from ydt_core.checkpoint.canonical import materialize_state_dict
from ydt_core.compile import CompileConfig
from ydt_core.device import device_type
from ydt_core.distributed.fsdp import YaFSDPConfig
from ydt_core.distributed.init import init_distributed, set_pg_timeouts
from ydt_core.distributed.parallel_dims import unflatten_mesh
from ydt_core.dtype import TORCH_DTYPE_MAP
from ydt_core.hf_format import HFFormat, parse_checkpoint_format
from ydt_core.model.lm import (
    LMTrainModelConfigRegistry,
    LMTrainModelOptimizationsConfig,
)
from ydt_core.nn.modules import ModuleConfigBase
from ydt_core.optimizations import OptimizationsConfig
from ydt_core.registry import ConfigRegistry
from ydt_core.yt import YTConfig, YTPath

from .utils import get_checkpoint_preserved_fqns, model_checkpoint_dtype
from .yt import (
    YTHuggingFaceStorageWriter,
    temp_dir,
    temp_local_yt_dir,
)

logger = logging.getLogger(__name__)


class YTTransfer(Protocol):
    """Transfer a checkpoint between YT and a shared local directory on one node."""

    def download(self, source: YTPath, destination: str) -> None: ...
    def upload(self, source: str, destination: YTPath) -> None: ...


class YTTransferConfig(ABC):
    type: ClassVar[str]

    @abstractmethod
    def build_transfer(self) -> YTTransfer: ...


transfer_registry = ConfigRegistry[YTTransferConfig](
    YTTransferConfig,  # type: ignore[type-abstract]
    entry_point_group="ydt.checkpoint_transfers",
)
type TransferConfig = Annotated[YTTransferConfig, transfer_registry.tyro_arg()]
type OptionalTransferConfig = Annotated[
    TransferConfig | None, transfer_registry.tyro_arg(optional=True)
]
transfer_registry.configure(TransferConfig)


def fill_convert_path_yt_config[T: pathlib.Path | YTPath](
    path: T, config: "ConvertModelCheckpointConfigBase"
) -> T:
    if isinstance(path, YTPath):
        return cast("T", attrs.evolve(path, yt_config=config.yt_config))
    return path


@attrs.define(slots=False)
class ConvertModelCheckpointConfigBase:
    yt_config: YTConfig = attrs.field(factory=YTConfig)
    load_dir: pathlib.Path | YTPath = attrs.field(
        default=tyro.constructors.MISSING_NONPROP,
        converter=attrs.Converter(fill_convert_path_yt_config, takes_self=True),  # type: ignore[misc, call-overload]
    )
    load_prefix_changes: dict[str, str] | None = None
    from_consolidated: bool = False
    load_format: Literal["canonical", "hf", "hf-legacy"] | None = "hf"
    save_dir: pathlib.Path | YTPath = attrs.field(
        default=tyro.constructors.MISSING_NONPROP,
        converter=attrs.Converter(fill_convert_path_yt_config, takes_self=True),  # type: ignore[misc, call-overload]
    )
    save_format: Literal["canonical", "hf", "hf-legacy"] = "hf"
    bos_token_id: int | None = None
    eos_token_id: int | None = None
    model: ModuleConfigBase[ModelWithModuleFqnToIndexMapping] = attrs.field(
        kw_only=True
    )
    optimizations: OptimizationsConfig[CompileConfig] | None = None
    dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    distributed: bool = False
    timeout_seconds: int = 1800
    yt_transfer: OptionalTransferConfig = attrs.field(
        factory=transfer_registry.build_default
    )

    def build_callable(self) -> Callable[[], None]:
        return partial(convert_model_checkpoint, config=self)


@attrs.define(slots=False)
class LMConvertModelCheckpointConfig(ConvertModelCheckpointConfigBase):
    model: LMTrainModelConfigRegistry = tyro.constructors.MISSING_NONPROP
    optimizations: LMTrainModelOptimizationsConfig | None = None


class HuggingFaceStorageWriterNoMetadata(HuggingFaceStorageWriter):
    def finish(
        self,
        metadata: dcp.metadata.Metadata,
        results: list[list[dcp.storage.WriteResult]],
    ) -> None: ...


class YTHuggingFaceStorageWriterNoMetadata(
    YTHuggingFaceStorageWriter, HuggingFaceStorageWriterNoMetadata
):
    def finish(
        self,
        metadata: dcp.metadata.Metadata,
        results: list[list[dcp.storage.WriteResult]],
    ) -> None: ...


class MergedShardMetadataReader(FileSystemReader):
    """``FileSystemReader`` that also reads ``use_collectives=False`` checkpoints."""

    _metadata_cache: Metadata | None = None

    def read_metadata(self) -> Metadata:
        if self._metadata_cache is None:
            self._metadata_cache = self._read_metadata()
        return self._metadata_cache

    def _read_metadata(self) -> Metadata:
        try:
            return super().read_metadata()  # global `.metadata` (use_collectives=True)
        except FileNotFoundError:
            pass
        ranks = sorted(
            int(p.name[len("__") : -len(_dcp_metadata_fn)])
            for p in pathlib.Path(self.path).glob(f"__*{_dcp_metadata_fn}")
        )
        if not ranks:
            raise FileNotFoundError(
                f"No `{_dcp_metadata_fn}` or `__<rank>{_dcp_metadata_fn}` in {self.path}"
            )
        merged = super().read_metadata(rank=ranks[0])
        for rank in ranks[1:]:
            shard = super().read_metadata(rank=rank)
            for fqn, tensor_metadata in shard.state_dict_metadata.items():
                base = merged.state_dict_metadata.get(fqn)
                if isinstance(base, TensorStorageMetadata) and isinstance(
                    tensor_metadata, TensorStorageMetadata
                ):
                    base.chunks.extend(tensor_metadata.chunks)
                else:
                    merged.state_dict_metadata[fqn] = tensor_metadata
            merged.storage_data.update(shard.storage_data)
        return merged


def init_node_mesh(timeout_seconds: int | None = None) -> DeviceMesh:
    init_distributed(enable_cpu_backend=not torch.accelerator.is_available())
    world_size = torch.distributed.get_world_size()
    world_mesh = init_device_mesh(device_type, (world_size,), mesh_dim_names=("world",))
    local_world_size = int(os.environ["LOCAL_WORLD_SIZE"])
    node_mesh = unflatten_mesh(
        world_mesh,
        mesh_sizes=(world_size // local_world_size, local_world_size),
        mesh_dim_names=("inter", "intra"),
    )
    if timeout_seconds is not None:
        set_pg_timeouts(
            timeout=timedelta(seconds=timeout_seconds),
            meshes=(world_mesh, node_mesh["intra"], node_mesh["inter"]),
        )
    return node_mesh


@overload
def convert_model_checkpoint(
    *,
    config: ConvertModelCheckpointConfigBase,
) -> None: ...


@overload
def convert_model_checkpoint(
    *,
    load_dir: pathlib.Path | YTPath,
    load_prefix_changes: dict[str, str] | None = ...,
    from_consolidated: bool = ...,
    load_hf: bool | None = ...,
    load_hf_format: HFFormat = ...,
    save_dir: pathlib.Path | YTPath,
    hf: bool = ...,
    hf_format: HFFormat = ...,
    bos_token_id: int | None = ...,
    eos_token_id: int | None = ...,
    model_config: ModuleConfigBase[ModelWithModuleFqnToIndexMapping],
    optimizations_config: OptimizationsConfig[CompileConfig] | None = ...,
    dtype: Literal["float32", "float16", "bfloat16"] = ...,
    distributed: bool = ...,
    node_mesh: DeviceMesh | None = ...,
    yt_transfer: YTTransferConfig | None = ...,
) -> None: ...


@torch.inference_mode()
def convert_model_checkpoint(  # noqa: PLR0912, PLR0915
    *,
    config: ConvertModelCheckpointConfigBase | None = None,
    load_dir: pathlib.Path | YTPath | None = None,
    load_prefix_changes: dict[str, str] | None = None,
    from_consolidated: bool = False,
    load_hf: bool | None = True,
    load_hf_format: HFFormat = HFFormat.DEFAULT,
    save_dir: pathlib.Path | YTPath | None = None,
    hf: bool = True,
    hf_format: HFFormat = HFFormat.DEFAULT,
    bos_token_id: int | None = None,
    eos_token_id: int | None = None,
    model_config: ModuleConfigBase[ModelWithModuleFqnToIndexMapping] | None = None,
    optimizations_config: OptimizationsConfig[CompileConfig] | None = None,
    dtype: Literal["float32", "float16", "bfloat16"] = "float32",
    distributed: bool = False,
    node_mesh: DeviceMesh | None = None,
    yt_transfer: YTTransferConfig | None = None,
) -> None:
    if config is not None:
        load_dir = config.load_dir
        load_prefix_changes = config.load_prefix_changes
        from_consolidated = config.from_consolidated
        load_hf, load_hf_format = parse_checkpoint_format(config.load_format)
        save_dir = config.save_dir
        hf, hf_format = parse_checkpoint_format(config.save_format)
        bos_token_id = config.bos_token_id
        eos_token_id = config.eos_token_id
        model_config = config.model
        optimizations_config = config.optimizations
        dtype = config.dtype
        distributed = config.distributed
        timeout_seconds = config.timeout_seconds
        yt_transfer = config.yt_transfer
    else:
        assert load_dir is not None
        assert save_dir is not None
        assert model_config is not None
        timeout_seconds = None

    if distributed and node_mesh is None:
        node_mesh = init_node_mesh(timeout_seconds)

    transfer = None
    if yt_transfer is not None and (
        isinstance(load_dir, YTPath) or isinstance(save_dir, YTPath)
    ):
        if node_mesh is not None and node_mesh["inter"].size() > 1:
            raise NotImplementedError("Local YT transfer requires a single node.")
        transfer = yt_transfer.build_transfer()

    with torch.device("meta"):
        model = model_config.build_module()
        assert isinstance(model, nn.Module)
    if optimizations_config is not None:
        attrs.evolve(optimizations_config, parallelism=None).apply(model)

    with contextlib.ExitStack() as stack:
        leader = node_mesh is None or node_mesh["intra"].get_local_rank() == 0
        if not isinstance(load_dir, YTPath):
            local_load_dir = load_dir
        elif transfer is None:
            local_load_dir = pathlib.Path(
                stack.enter_context(temp_local_yt_dir(load_dir, node_mesh))
            )
        else:
            local_load_dir = pathlib.Path(stack.enter_context(temp_dir(node_mesh)))
            if leader:
                transfer.download(load_dir, str(local_load_dir))
            if node_mesh is not None:
                torch.distributed.barrier(group=node_mesh.get_group("intra"))

        output = save_dir
        if isinstance(save_dir, YTPath) and transfer is not None:
            output = pathlib.Path(stack.enter_context(temp_dir(node_mesh)))

        save_consolidated_model_checkpoint(
            model,
            save_dir=output,
            dtype=dtype,
            hf=hf,
            hf_format=hf_format,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            load_dir=local_load_dir,
            load_prefix_changes=load_prefix_changes,
            from_consolidated=from_consolidated,
            load_hf=load_hf,
            load_hf_format=load_hf_format,
            optimizations_config=optimizations_config,
        )

        if isinstance(save_dir, YTPath) and transfer is not None:
            # All ranks must finish their shards before the leader starts uploading.
            if node_mesh is not None:
                torch.distributed.barrier(group=node_mesh.get_group("intra"))
            if leader:
                transfer.upload(str(output), save_dir)


class FlattenLoadPlanner(DefaultLoadPlanner):
    def set_up_planner(
        self,
        state_dict: Any,
        metadata: Metadata | None = None,
        is_coordinator: bool = False,
    ) -> None:
        super().set_up_planner(
            {k: v.view(-1) for k, v in state_dict.items()}, metadata, is_coordinator
        )


def save_consolidated_model_checkpoint(  # noqa: PLR0912, PLR0915
    model: ModelWithModuleFqnToIndexMapping,
    save_dir: pathlib.Path | YTPath,
    dtype: str | None = None,
    *,
    hf: bool = True,
    hf_format: HFFormat = HFFormat.DEFAULT,
    bos_token_id: int | None = None,
    eos_token_id: int | None = None,
    load_dir: pathlib.Path | None = None,
    load_prefix_changes: dict[str, str] | None = None,
    from_consolidated: bool = False,
    load_hf: bool | None = True,
    load_hf_format: HFFormat = HFFormat.DEFAULT,
    optimizations_config: OptimizationsConfig[CompileConfig] | None = None,
) -> None:
    """Write HF weights by default, or canonical weights with hf=False.

    When reading a checkpoint, load_hf selects HF (True), canonical (False)
    or unconverted runtime weights (None). Input and output layouts may differ.
    """
    state_dict = model.state_dict()
    save_dtype = TORCH_DTYPE_MAP[dtype] if dtype is not None else None
    preserved_fqns: set[str] = set()
    if save_dtype is not None:
        preserved_fqns = get_checkpoint_preserved_fqns(cast("nn.Module", model))
    if hf and isinstance(model, ModelWithHFStateDictAdapter):
        consolidated_fqn_to_index = model.hf_fqn_to_index_mapping(hf_format=hf_format)
    elif isinstance(model, ModelWithCanonicalStateDictAdapter):
        consolidated_fqn_to_index = model.canonical_fqn_to_index_mapping
    else:
        consolidated_fqn_to_index = model.fqn_to_index_mapping
    save_dir.mkdir(exist_ok=True)
    storage_writer = (
        YTHuggingFaceStorageWriterNoMetadata(
            save_dir, fqn_to_index_mapping=consolidated_fqn_to_index
        )
        if isinstance(save_dir, YTPath)
        else HuggingFaceStorageWriterNoMetadata(
            str(save_dir), fqn_to_index_mapping=consolidated_fqn_to_index
        )
    )
    source_metadata = None
    if load_dir is not None:
        storage_reader: HuggingFaceStorageReader | MergedShardMetadataReader
        if from_consolidated:
            storage_reader = HuggingFaceStorageReader(str(load_dir))
            checkpoint_load_id = None
        else:
            storage_reader = MergedShardMetadataReader(load_dir)
            checkpoint_load_id = None
        source_metadata = storage_reader.read_metadata().state_dict_metadata
    index_to_fqns = model.index_to_fqns_mapping
    index_to_metadata: dict[int, dcp.metadata.Metadata] = {}
    if torch.distributed.is_initialized():
        index_to_src_rank: dict[int, int] = {
            index: index % torch.distributed.get_world_size() for index in index_to_fqns
        }
    index_to_filename = {
        index: _gen_file_name(index, max(index_to_fqns)) for index in index_to_fqns
    }
    for index, fqns in index_to_fqns.items():
        if (
            torch.distributed.is_initialized()
            and index_to_src_rank[index] != torch.distributed.get_rank()
        ):
            continue
        begin = time.monotonic()
        logger.info(f"Saving {index_to_filename[index]}.")
        index_state_dict = {fqn: cast("torch.Tensor", state_dict[fqn]) for fqn in fqns}
        if load_dir is not None:
            native_names = {
                id(tensor): fqn
                for fqn, tensor in index_state_dict.items()
                if tensor.is_meta
            }
            if load_hf is not None:
                if isinstance(model, ModelWithCanonicalStateDictAdapter):
                    index_state_dict = model.convert_state_dict_to_canonical(
                        index_state_dict
                    )
                if load_hf and isinstance(model, ModelWithHFStateDictAdapter):
                    index_state_dict = model.convert_state_dict_to_hf(
                        index_state_dict, hf_format=load_hf_format
                    )
            if load_prefix_changes is not None:
                index_state_dict = {
                    f"{f'{change}.' if change else ''}{k.removeprefix(f'{prefix}.') if prefix else k}": v
                    for k, v in index_state_dict.items()
                    for prefix, change in load_prefix_changes.items()
                    if not prefix or k.startswith(f"{prefix}.")
                }
            if source_metadata is not None:
                for fqn, tensor in index_state_dict.items():
                    tensor_metadata = source_metadata.get(fqn)
                    load_dtype = (
                        tensor_metadata.properties.dtype
                        if isinstance(tensor_metadata, TensorStorageMetadata)
                        else tensor.dtype
                    )
                    # Simple renames retain the template. Packed keys need their source dtype until unpacked.
                    native_name = native_names.get(id(tensor))
                    if save_dtype is not None and native_name is not None:
                        load_dtype = model_checkpoint_dtype(
                            native_name, load_dtype, save_dtype, preserved_fqns
                        )
                    if tensor.is_meta or tensor.dtype != load_dtype:
                        index_state_dict[fqn] = torch.empty_like(
                            tensor,
                            device="cpu" if tensor.is_meta else tensor.device,
                            dtype=load_dtype,
                        )
            dcp.state_dict_loader.load(
                index_state_dict,
                checkpoint_id=checkpoint_load_id,
                storage_reader=storage_reader,
                planner=(
                    FlattenLoadPlanner()
                    if (
                        load_hf is None
                        and optimizations_config is not None
                        and optimizations_config.parallelism is not None
                        and (
                            (fsdp_config := optimizations_config.parallelism.fsdp)
                            is not None
                        )
                        and isinstance(fsdp_config, YaFSDPConfig)
                    )
                    else None
                ),
                no_dist=True,
            )
            if load_prefix_changes is not None:
                index_state_dict = {
                    f"{f'{prefix}.' if prefix else ''}{k.removeprefix(f'{change}.') if change else k}": v
                    for k, v in index_state_dict.items()
                    for prefix, change in load_prefix_changes.items()
                    if not change or k.startswith(f"{change}.")
                }
            if load_hf is not None:
                if load_hf and isinstance(model, ModelWithHFStateDictAdapter):
                    index_state_dict = model.convert_state_dict_from_hf(
                        index_state_dict, hf_format=load_hf_format
                    )
                if isinstance(model, ModelWithCanonicalStateDictAdapter):
                    index_state_dict = model.convert_state_dict_from_canonical(
                        index_state_dict
                    )
        if save_dtype is not None:
            for fqn, tensor in index_state_dict.items():
                index_state_dict[fqn] = tensor.to(
                    model_checkpoint_dtype(
                        fqn, tensor.dtype, save_dtype, preserved_fqns
                    )
                )
        if isinstance(model, ModelWithCanonicalStateDictAdapter):
            index_state_dict = model.convert_state_dict_to_canonical(index_state_dict)
        if hf and isinstance(model, ModelWithHFStateDictAdapter):
            index_state_dict = model.convert_state_dict_to_hf(
                index_state_dict, hf_format=hf_format
            )
        index_state_dict = materialize_state_dict(index_state_dict, consume=True)
        metadata = dcp.state_dict_saver.save(
            state_dict=index_state_dict,
            storage_writer=storage_writer,
            no_dist=True,
            use_collectives=False,
        )
        index_to_metadata[index] = metadata
        logger.info(
            f"Finished saving {index_to_filename[index]} in {time.monotonic() - begin:.2f} seconds."
        )
    if torch.distributed.is_initialized():
        if torch.distributed.get_rank() == 0:
            begin = time.monotonic()
            logger.info(f"Gathering metadata of {index_to_filename[index]}.")
            object_gather_list: list[dict[int, dcp.metadata.Metadata] | None] = [
                None for _ in range(torch.distributed.get_world_size())
            ]
        torch.distributed.gather_object(
            index_to_metadata,
            **(
                {"object_gather_list": object_gather_list}  # type: ignore[arg-type]
                if torch.distributed.get_rank() == 0
                else {}
            ),
        )
        if torch.distributed.get_rank() == 0:
            index_to_metadata = {
                index: metadata
                for index_to_metadata in cast(
                    "list[dict[int, dcp.metadata.Metadata]]", object_gather_list
                )
                for index, metadata in index_to_metadata.items()
            }
            logger.info(
                f"Finished gathering metadata of {index_to_filename[index]} in {time.monotonic() - begin:.2f} seconds."
            )
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        save_metadata(
            dict(sorted(index_to_metadata.items())),
            fqn_to_index=consolidated_fqn_to_index,
            storage_writer=storage_writer,
        )
        if hf and isinstance(model, ModelWithHFStateDictAdapter):
            config_path = save_dir.joinpath("config.json")
            with (
                config_path.write_from_stream("w")
                if isinstance(config_path, YTPath)
                else open(config_path, "w")
            ) as f:
                json.dump(
                    model.build_hf_config_dict(
                        dtype=dtype,
                        bos_token_id=bos_token_id,
                        eos_token_id=eos_token_id,
                    ),
                    f,
                    indent=4,
                )


def save_metadata(
    index_to_metadata: dict[int, dcp.metadata.Metadata],
    fqn_to_index: dict[str, int],
    storage_writer: HuggingFaceStorageWriterNoMetadata,
) -> None:
    storage_md: dict[str, str] = {}
    total_size = 0
    for metadata in index_to_metadata.values():
        storage_md.update(
            {
                fqn: _gen_file_name(fqn_to_index[fqn], max(fqn_to_index.values()))
                for fqn in metadata.state_dict_metadata
            }
        )
        total_size += sum(
            [
                (
                    functools.reduce(operator.mul, tensor_metadata.size, 1)
                    * tensor_metadata.properties.dtype.itemsize
                )
                for tensor_metadata in cast(
                    "dict[str, dcp.metadata.TensorStorageMetadata]",
                    metadata.state_dict_metadata,
                ).values()
            ]
        )
    metadata_to_write = {
        "metadata": {"total_size": total_size},
        "weight_map": storage_md,
    }
    metadata_path = storage_writer.fs.concat_path(
        storage_writer.path, f"{_metadata_fn}"
    )
    with storage_writer.fs.create_stream(metadata_path, "w") as metadata_file:
        json.dump(metadata_to_write, metadata_file, indent=2)
