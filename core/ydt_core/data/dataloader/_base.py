import abc
import functools
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any, Literal, Self, cast

import attrs
import torchdata.nodes as tn
import tyro

from ydt_core.data.batch import (
    Batch,
    BatchIterableConfigBase,
    CPBatch,
    ResettableIterator,
)
from ydt_core.data.batchers import BatcherConfig
from ydt_core.data.batchers.by_total_size_of_samples import (
    BatcherByTotalSizeOfSamplesConfig,
)
from ydt_core.data.batchers.by_total_size_of_samples_with_split import (
    BatcherByTotalSizeOfSamplesWithSplitConfig,
)
from ydt_core.data.dataloader.batch_dist import broadcast_pytree, scatter_pytree_list
from ydt_core.data.dataset import DatasetConfig
from ydt_core.data.item import Item
from ydt_core.data.mappers import MapperConfigProtocol
from ydt_core.data.process_backed_node import ProcessBackedNode
from ydt_core.data.sample import Sample
from ydt_core.data.splitters import SplitterConfig
from ydt_core.device import device_type
from ydt_core.distributed.parallel_dims import ParallelDims
from ydt_core.nn.modules import replace_if_missing
from ydt_core.yt import YTConfig, YTTablePath

if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh


class ClosableLoader[T](tn.Loader[T]):  # type: ignore[misc]
    def __init__(
        self,
        root: tn.BaseNode[T],
        restart_on_stop_iteration: bool = True,
        process_node: ProcessBackedNode[T] | None = None,
    ) -> None:
        super().__init__(root, restart_on_stop_iteration)
        self.process_node = process_node

    def close(self) -> None:
        if self.process_node is not None:
            self.process_node.shutdown()
        self.root.shutdown()


class ParallelAwareLoader[T](ClosableLoader[T]):
    def __init__(
        self,
        root: tn.BaseNode[T],
        *,
        restart_on_stop_iteration: bool = True,
        rank: int,
        world_size: int,
        process_node: ProcessBackedNode[T] | None = None,
    ):
        super().__init__(root, restart_on_stop_iteration)
        self.rank = rank
        self.world_size = world_size
        self.process_node = process_node

    def state_dict(self) -> dict[str, Any]:
        return {
            f"rank_{self.rank}": super().state_dict(),
            "world_size": self.world_size,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if self.world_size != state_dict["world_size"]:
            raise ValueError(
                f"world_size is inconsistent before ({state_dict['world_size']})"
                f" and after ({self.world_size}) checkpoint, "
                "dataloader resharding is not supported yet."
            )
        super().load_state_dict(state_dict[f"rank_{self.rank}"])


def fill_dataset_yt_config(
    dataset: DatasetConfig, self: "DataLoaderConfigBase[Sample, Batch]"
) -> DatasetConfig:
    if (
        self.yt_config is tyro.constructors.MISSING_NONPROP
        or dataset.sources_with_weights is tyro.constructors.MISSING_NONPROP
    ):
        return dataset
    return attrs.evolve(
        dataset,
        sources_with_weights=[
            attrs.evolve(
                source_with_weight,
                source=(
                    (
                        replace_if_missing(
                            source_with_weight.source, yt_config=self.yt_config
                        )
                    )
                    if isinstance((source := source_with_weight.source), YTTablePath)
                    else source
                ),
            )
            for source_with_weight in dataset.sources_with_weights
        ],
    )


@attrs.define(slots=False)
class DataLoaderConfigBase[SampleT: Sample, BatchT: Batch](
    abc.ABC,
    BatchIterableConfigBase[BatchT],
):
    """Base class for data loaders.

    Subclasses are supposed to specialize on data type (i.e. specify supported mappers)
    and reuse base interface and node building logic.

    Data loading pipeline is the following:
    - Dataset yields table rows parsed into dict[str, Any] (i.e. Item)
    - item_mappers implement Item processing logic
    - sample_list_to_batch_mapper maps Items into Samples
      (which represent a sample in a form which can be passed into a model as input)
    - sample_mappers implement sample processing logic
    - Samples are optionally split into chunks of size not greater than max_sample_size
    - Samples are batched into batches with total size of samples of total_batch_size.
    - batch_mappers implement Batch processing logic
    - underlying tensor memory is pinned to the current device.
    - batches are prefetched with a factor of prefetch_factor.
    """

    yt_config: YTConfig | None = tyro.constructors.MISSING_NONPROP
    dataset: DatasetConfig = attrs.field(
        factory=DatasetConfig,
        converter=attrs.Converter(fill_dataset_yt_config, takes_self=True),  # type: ignore[misc, call-overload]
    )
    """Config of a dataset to read table rows from."""
    item_to_sample_mapper: MapperConfigProtocol[Item, SampleT] = attrs.field(
        kw_only=True
    )
    """Config of a mapper which builds samples from processed dataset items."""
    splitter: SplitterConfig | None = None
    """Config of a splitter which splits samples (e.g. if they exceed some size)."""
    batcher: BatcherConfig = tyro.constructors.MISSING_NONPROP
    """Config of a batcher which aggregates samples into batches."""
    sample_list_to_batch_mapper: MapperConfigProtocol[list[SampleT], BatchT] = (
        attrs.field(kw_only=True)
    )
    """Config of a mapper which builds batches from sample lists."""
    pad_batch_to: int | None = None
    drop_last: bool = True
    """Whether to drop the last batch."""
    prefetch_factor: int | None = 4
    """Number of batches to prefetch."""
    pin_memory: bool = True
    """Whether to pin memory."""
    num_workers_per_mapper: int = 1
    worker_method: Literal["thread", "process"] = "process"
    """Frequency of saving state measured in batches per worker"""
    snapshot_frequency: int = 128
    offload: bool = True
    """Optional dedicated-process hosting for CPU preprocessing."""

    @property
    @abc.abstractmethod
    def item_to_item_mappers(self) -> Sequence[MapperConfigProtocol[Item, Item]]: ...

    """Sequence of mapper configs which specify mappings over dataset items.

    Useful for pre-sample processing (e.g. tokenization).
    """

    @property
    @abc.abstractmethod
    def sample_to_sample_mappers(
        self,
    ) -> Sequence[MapperConfigProtocol[SampleT, SampleT]]: ...

    """Sequence of mapper configs which specify mappings over samples."""

    @property
    @abc.abstractmethod
    def batch_to_batch_mappers(
        self,
    ) -> Sequence[MapperConfigProtocol[BatchT, BatchT]]: ...

    """Sequence of mapper configs which specify mappings over batches."""

    @property
    def source_tags(self) -> list[str]:
        return self.dataset.source_tags

    @property
    def max_sample_size(self) -> int | None:
        max_sample_size = None
        if self.splitter is not None:
            max_sample_size = self.splitter.max_sample_size
        if (
            isinstance(self.batcher, BatcherByTotalSizeOfSamplesWithSplitConfig)
            and self.batcher.max_sample_size is not None
        ):
            max_sample_size = (
                min(max_sample_size, self.batcher.max_sample_size)
                if max_sample_size is not None
                else self.batcher.max_sample_size
            )
        if (max_batch_size := self.max_batch_size) is not None:
            max_sample_size = (
                min(max_batch_size, max_sample_size)
                if max_sample_size is not None
                else max_batch_size
            )
        return max_sample_size

    @property
    def max_batch_size(self) -> int | None:
        if isinstance(self.batcher, BatcherByTotalSizeOfSamplesWithSplitConfig):
            return self.batcher.total_sample_size
        elif isinstance(self.batcher, BatcherByTotalSizeOfSamplesConfig):
            return self.batcher.max_total_sample_size
        elif self.splitter is not None:
            return self.splitter.max_sample_size * self.batcher.number_of_samples
        else:
            return None

    @property
    def vocab_size(self) -> int | None:
        return None

    def build_preprocessing_node(
        self, *, rank: int | None = None, world_size: int | None = None
    ) -> tn.BaseNode[BatchT]:
        return _build_preprocessing_node(self, rank=rank, world_size=world_size)

    def _build_iterable(
        self,
        *,
        prefetch_scale_factor: int = 1,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> ClosableLoader[BatchT]:
        node: tn.BaseNode[BatchT]
        process_node: ProcessBackedNode[BatchT] | None = None
        if self.offload:
            process_node = ProcessBackedNode(
                functools.partial(
                    self.build_preprocessing_node,
                    rank=rank,
                    world_size=world_size,
                )
            )
            node = process_node
        else:
            node = self.build_preprocessing_node(
                rank=rank,
                world_size=world_size,
            )
        if self.pin_memory:
            node = tn.PinMemory(node)
        if self.prefetch_factor is not None:
            node = tn.Prefetcher(
                node,
                prefetch_factor=self.prefetch_factor * prefetch_scale_factor,
                snapshot_frequency=self.snapshot_frequency,
            )
        if rank is not None and world_size is not None:
            return ParallelAwareLoader(
                node,
                rank=rank,
                world_size=world_size,
                process_node=process_node,
            )
        else:
            return ClosableLoader(node, process_node=process_node)

    def build_iterable(
        self,
        *,
        prefetch_scale_factor: int = 1,
        parallel_dims: ParallelDims | None = None,
        dp_worker_rank: int | None = None,
        dp_worker_world_size: int | None = None,
    ) -> "ClosableLoader[BatchT] | ParallelAwareBatchIterable[BatchT]":
        if parallel_dims is None:
            return self._build_iterable(
                prefetch_scale_factor=prefetch_scale_factor,
                rank=dp_worker_rank,
                world_size=dp_worker_world_size,
            )
        else:
            return ParallelAwareBatchIterable(
                self,
                parallel_dims=parallel_dims,
                prefetch_scale_factor=prefetch_scale_factor,
            )


def _build_preprocessing_node[
    SampleT: Sample,
    BatchT: Batch,
](
    config: DataLoaderConfigBase[SampleT, BatchT],
    *,
    rank: int | None = None,
    world_size: int | None = None,
) -> tn.BaseNode[BatchT]:
    """Build the CPU-only portion of the data graph in the calling process."""
    node = config.dataset.build_node(
        rank=rank,
        world_size=world_size,
    )
    node = tn.ParallelMapper(
        node,
        map_fn=functools.partial(
            functools.reduce,
            _reduce_fn,
            [
                *(
                    mapper_config.build_map_fn()
                    for mapper_config in config.item_to_item_mappers
                ),
                config.item_to_sample_mapper.build_map_fn(),
                *(
                    mapper_config.build_map_fn()
                    for mapper_config in config.sample_to_sample_mappers
                ),
            ],
        ),
        num_workers=config.num_workers_per_mapper,
        method=config.worker_method,
        multiprocessing_context="spawn",
    )
    if config.splitter is not None:
        node = config.splitter.build_node(node)
    node = config.batcher.build_node(node)
    return tn.ParallelMapper(
        node,
        map_fn=functools.partial(
            functools.reduce,
            _reduce_fn,
            [
                config.sample_list_to_batch_mapper.build_map_fn(),
                *(
                    mapper_config.build_map_fn()
                    for mapper_config in config.batch_to_batch_mappers
                ),
                *(
                    (functools.partial(pad_batch, pad_to=config.pad_batch_to),)
                    if config.pad_batch_to is not None
                    else ()
                ),
            ],
        ),
        num_workers=config.num_workers_per_mapper,
        method=config.worker_method,
        multiprocessing_context="spawn",
    )


class ParallelAwareBatchIterable[BatchT: Batch](Iterable[BatchT]):
    def __init__[SampleT: Sample](
        self,
        dataloader_config: DataLoaderConfigBase[SampleT, BatchT],
        parallel_dims: ParallelDims,
        prefetch_scale_factor: int = 1,
    ):
        self.parallel_dims = parallel_dims
        self.batch_iterable: ClosableLoader[BatchT] | None
        if parallel_dims.dp_enabled:
            dp_mesh = parallel_dims.meshes["dp"]
            if parallel_dims.dp_worker_enabled:
                dp_worker_mesh = parallel_dims.global_meshes["dp_worker"]
                intra_worker_world_size = dp_worker_mesh["intra"].size()
                prefetch_scale_factor *= intra_worker_world_size
            else:
                dp_worker_mesh = None
        else:
            dp_mesh = None
        cp_mesh = parallel_dims.meshes["cp"] if parallel_dims.cp_enabled else None
        pp_mesh = parallel_dims.meshes["pp"] if parallel_dims.pp_enabled else None
        if (
            (cp_mesh is None or cp_mesh.get_local_rank() == 0)
            and (pp_mesh is None or pp_mesh.get_local_rank() == 0)
            and (
                dp_mesh is None
                or dp_worker_mesh is None
                or dp_worker_mesh["intra"].get_local_rank() == 0
            )
        ):
            self.batch_iterable = dataloader_config._build_iterable(
                rank=(
                    (
                        dp_worker_mesh["inter"].get_local_rank()
                        if dp_worker_mesh is not None
                        else dp_mesh.get_local_rank()
                    )
                    if dp_mesh is not None
                    else None
                ),
                world_size=(
                    (
                        dp_worker_mesh["inter"].size()
                        if dp_worker_mesh is not None
                        else dp_mesh.size()
                    )
                    if dp_mesh is not None
                    else None
                ),
                prefetch_scale_factor=prefetch_scale_factor,
            )
        else:
            self.batch_iterable = None

    def __iter__(self) -> "ParallelAwareBatchIterator[BatchT]":
        return ParallelAwareBatchIterator(
            iter(self.batch_iterable) if self.batch_iterable is not None else None,
            parallel_dims=self.parallel_dims,
        )

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if self.batch_iterable is not None:
            self.batch_iterable.load_state_dict(state_dict)
        else:
            assert len(state_dict) == 0

    def state_dict(self) -> dict[str, Any]:
        return (
            self.batch_iterable.state_dict() if self.batch_iterable is not None else {}
        )

    def close(self) -> None:
        if self.batch_iterable is not None:
            self.batch_iterable.close()


class ParallelAwareBatchIterator[BatchT: Batch](ResettableIterator[BatchT]):
    def __init__(
        self,
        batch_iterator: ResettableIterator[BatchT] | None,
        parallel_dims: ParallelDims,
    ):
        self._batch_iterator = batch_iterator
        if parallel_dims.dp_enabled:
            self.dp_mesh: DeviceMesh | None = parallel_dims.meshes["dp"]
            if parallel_dims.dp_worker_enabled:
                self.dp_worker_mesh: DeviceMesh | None = parallel_dims.global_meshes[
                    "dp_worker"
                ]
            else:
                self.dp_worker_mesh = None
        else:
            self.dp_mesh = None
        if parallel_dims is not None and parallel_dims.cp_enabled:
            self.cp_mesh: DeviceMesh | None = parallel_dims.meshes["cp"]
        else:
            self.cp_mesh = None
        if parallel_dims.pp_enabled:
            self.pp_mesh: DeviceMesh | None = parallel_dims.meshes["pp"]
        else:
            self.pp_mesh = None

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> BatchT:
        # Only the (pp=0, dp_intra=0, cp=0) rank reads data;
        # DP-intra and CP scatter batches to peers in the same PP slice
        # Non-PP slices stay idle until the final PP broadcast below.
        if self.pp_mesh is None or self.pp_mesh.get_local_rank() == 0:
            if self.cp_mesh is None or self.cp_mesh.get_local_rank() == 0:
                if self.dp_mesh is not None and self.dp_worker_mesh is not None:
                    if self.dp_worker_mesh["intra"].get_local_rank() == 0:
                        assert self._batch_iterator is not None
                        batches = [
                            next(self._batch_iterator).to(
                                device_type, non_blocking=True
                            )
                            for _ in range(self.dp_worker_mesh["intra"].size())
                        ]
                    batch = scatter_pytree_list(
                        (
                            batches
                            if self.dp_worker_mesh["intra"].get_local_rank() == 0
                            else None
                        ),
                        group=self.dp_worker_mesh.get_group("intra"),
                    )
                else:
                    assert self._batch_iterator is not None
                    batch = next(self._batch_iterator).to(
                        device_type, non_blocking=True
                    )
            if self.cp_mesh is not None:
                if self.cp_mesh.get_local_rank() == 0:
                    assert isinstance(batch, CPBatch)
                    batches = cast(
                        "list[BatchT]",
                        cp_split_batch(batch, self.cp_mesh.size()),
                    )
                batch = scatter_pytree_list(
                    batches if self.cp_mesh.get_local_rank() == 0 else None,
                    group=self.cp_mesh.get_group(),
                )
        if self.pp_mesh is not None:
            batch = broadcast_pytree(
                batch if self.pp_mesh.get_local_rank() == 0 else None,
                group=self.pp_mesh.get_group(),
            )
        return batch

    def reset(self) -> None:
        if self._batch_iterator is not None:
            self._batch_iterator.reset()


def pad_batch[BatchT: Batch](batch: BatchT, pad_to: int) -> BatchT:
    return batch.pad(size=pad_to)


def cp_split_batch[BatchT: CPBatch](batch: BatchT, cp_world_size: int) -> list[BatchT]:
    if batch.padded_size % cp_world_size != 0:
        batch = batch.pad(size=(batch.size // cp_world_size + 1) * cp_world_size)
    return batch.cp_split(cp_world_size)


def _reduce_fn(r: Any, f: Callable[[Any], Any]) -> Any:
    return f(r)
