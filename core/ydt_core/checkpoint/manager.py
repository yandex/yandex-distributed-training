# adopted from https://github.com/pytorch/torchtitan/blob/main/torchtitan/components/checkpoint.py
import contextlib
import logging
import pathlib
import queue
import re
import shutil
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from enum import Enum
from functools import reduce
from operator import mul
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast, overload

import attrs
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.distributed.checkpoint._async_process_executor as async_process_executor
import tyro
from torch.distributed._functional_collectives import all_reduce
from torch.distributed._shard.sharded_tensor.api import ShardedTensor
from torch.distributed.checkpoint import _version
from torch.distributed.checkpoint._nested_dict import flatten_state_dict
from torch.distributed.checkpoint.default_planner import (
    DefaultLoadPlanner as DCPDefaultLoadPlanner,
)
from torch.distributed.checkpoint.default_planner import (
    DefaultSavePlanner,
)
from torch.distributed.checkpoint.metadata import Metadata, TensorStorageMetadata
from torch.distributed.checkpoint.planner import LoadPlan
from torch.distributed.checkpoint.planner_helpers import _create_read_items
from torch.distributed.checkpoint.staging import AsyncStager, DefaultStager
from torch.distributed.checkpoint.state_dict import StateDictOptions
from torch.distributed.checkpoint.state_dict_saver import (
    AsyncCheckpointerType,
    AsyncSaveResponse,
)
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

from ydt_core.adapters import (
    ModelWithModuleFqnToIndexMapping,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from ydt_core.compile import CompileConfig
from ydt_core.device import device_type
from ydt_core.dtype import TORCH_DTYPE_MAP
from ydt_core.gc import GarbageCollector
from ydt_core.hf_format import parse_checkpoint_format
from ydt_core.nn.modules import replace_if_missing
from ydt_core.optimizations import OptimizationsConfig
from ydt_core.yt import YTPath

from ._base import CheckpointManagerConfigBase, CheckpointManagerProtocol
from .canonical import from_canonical, to_canonical
from .convert import convert_model_checkpoint
from .embedding import expand_hf_embedding_shards, hf_row_sharded_embedding_views
from .hf_reader import HuggingFaceCheckpointReader
from .rank_local import RankLocalSavePlanner, WorldSizeCheckingReader
from .utils import get_checkpoint_save_dtypes
from .yt import (
    YTFileSystemReader,
    YTFileSystemWriter,
    temp_local_yt_dir,
)

if TYPE_CHECKING:
    from torch.distributed.checkpoint.storage import StorageReader

logger = logging.getLogger(__name__)


class AsyncMode(Enum):
    DISABLED = "disabled"
    ASYNC = "async"
    ASYNC_WITH_PINNED_MEM = "async-with-pinned-mem"


class Terminate:
    pass


def purge_thread(purge_queue: queue.Queue[pathlib.Path | YTPath | Terminate]) -> None:
    """Thread to purge the old checkpoints.

    This is only used when keep_latest_k > 0.

    Args:
        purge_queue (queue.Queue): The queue to receive the path to purge and Terminate signal.
    """
    try:
        while True:
            path = purge_queue.get()
            if isinstance(path, Terminate):
                return
            rmtree(path, ignore_errors=True)
    finally:
        logger.info("Destroying the purge thread.")


def fill_save_consolidated_model_format(
    save_consolidated_model_format: Literal["canonical", "hf", "hf-legacy"],
    self: "CheckpointManagerConfig",
) -> Literal["canonical", "hf", "hf-legacy"]:
    if save_consolidated_model_format is tyro.MISSING:
        return self.save_model_format if self.save_model_format is not None else "hf"
    return save_consolidated_model_format


def fill_initial_load_path_yt_config[T: pathlib.Path | YTPath](
    initial_load_path: T, self: "CheckpointManagerConfigBase[CheckpointManagerProtocol]"
) -> T:
    if self.yt_config is tyro.constructors.MISSING_NONPROP:
        return initial_load_path
    return (
        cast("T", replace_if_missing(initial_load_path, yt_config=self.yt_config))
        if isinstance(initial_load_path, YTPath)
        else initial_load_path
    )


@attrs.define(slots=False)
class CheckpointManagerConfig(CheckpointManagerConfigBase["CheckpointManager"]):
    type: ClassVar = "Native"

    initial_load_path: pathlib.Path | YTPath | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(
            attrs.Converter(fill_initial_load_path_yt_config, takes_self=True),  # type: ignore[misc, call-overload]
        ),
    )
    """
    This option specifies the path to the initial checkpoint to load, which is
    particularly useful for resuming training from a previous run with a
    different output path or when loading a checkpoint from a pre-trained model.
    If the checkpoint folder for the current run is not empty, this option will
    be ignored. This feature allows users to load an initial checkpoint from a
    different folder and continue training, saving new checkpoints to the
    specified folder without affecting the existing ones.

    Note that the path should contain the full path to the checkpoint folder,
    including the step number, if any; for example,
    "//pre_train/checkpoints/llama3/llama3_8b/step_10000".
    """

    initial_load_model_only: bool = True
    """
    This option specifies if only the model should be loaded during the initial
    checkpoint load. The option is only used when `initial_load_path` is
    specified. If False, the checkpoint at `initial_load_path` is treated as a
    standard training checkpoint, including optimizer, lr scheduler, training
    states, etc.
    """

    initial_load_from_consolidated: bool = attrs.field(default=True)
    """
    Enable the use of HuggingFace's safetensors format for checkpointing. The
    option is only used when `initial_load_path` is specified.
    `initial_load_model_only` must be true because safetensors doesn't support
    saving non-tensors.
    """

    @initial_load_from_consolidated.validator
    def validate_initial_load_from_consolidated(
        self, attribute: "attrs.Attribute[bool]", value: bool
    ) -> None:
        if value and not self.initial_load_model_only:
            raise ValueError("Only model can be loaded from consolidated checkpoint.")

    initial_load_model_format: Literal["canonical", "hf", "hf-legacy"] | None = "hf"

    initial_load_model_prefix_changes: dict[str, str] | None = None

    save_model_dtype: Literal["float32", "float16", "bfloat16"] = "bfloat16"

    save_model_format: Literal["canonical", "hf", "hf-legacy"] | None = "hf"
    save_consolidated_model: bool = True
    save_consolidated_model_format: Literal["canonical", "hf", "hf-legacy"] = (
        attrs.field(
            default=tyro.MISSING,
            converter=attrs.Converter(  # type: ignore[misc, call-overload]
                fill_save_consolidated_model_format,
                takes_self=True,
            ),
        )
    )

    change_format_on_cpu: bool = False

    @save_consolidated_model_format.validator
    def validate_save_consolidated_model_format(
        self,
        attribute: "attrs.Attribute[Literal['canonical', 'hf', 'hf-legacy']]",
        value: Literal["canonical", "hf", "hf-legacy"],
    ) -> None:
        if value is tyro.MISSING:
            return
        if self.save_model_format is not None and value != self.save_model_format:
            raise ValueError(
                "When save_model_format is not None, save_consolidated_model_format"
                " must be the same as save_model_format."
            )

    async_mode: AsyncMode = AsyncMode.DISABLED
    """
    Which async checkpoint mode to use. Currently there are 3 different modes.
    - "disabled": synchronized checkpointing will be used.
    - "async": torch.distributed.checkpoint.async_save will be used.
    - "async_with_pinned_mem": this option utilizes a dedicated pinned memory space and
      creates a separate process for faster GPU->CPU transfer performance and
      eliminating GIL contention. The cost is increased CPU memory usage. If
      insufficient CPU memory is available, performance may degrade due to
      memory paging. For most users, "async" should suffice as the performance
      overhead is typically small (on the order of tens of seconds) compared to
      checkpointing frequency. This mode can be employed to pursue near-zero
      checkpointing times (e.g., < 1 second) given appropriate hardware support
      such as ample CPU memory and fast PCIe.
    """

    use_collectives: bool = True
    """
    Set to False to avoid Gloo collectives in checkpoint save processes.
    This writes per-rank metadata and requires the same world size on load.
    """

    keep_latest_k: int | None = attrs.field(
        default=cast("int | None", 2),
        validator=attrs.validators.optional(attrs.validators.gt(1)),
    )
    """
    Keeps only the latest k checkpoints, and purging older ones. If None, keep all
    checkpoints. K cannot be 1 as the last one may be in the process of being
    saved. As a result, the metadata of the last one may not be ready yet.
    """

    keep_freq: int | None = attrs.field(default=None)
    """Interval between persisted checkpoints in steps."""

    @keep_freq.validator
    def validate_keep_freq(
        self, attribute: "attrs.Attribute[int | None]", value: int | None
    ) -> None:
        if self.freq is None:
            if value is not None:
                raise ValueError("keep_freq must be None when freq is None.")
            return
        if value is not None and value % self.freq != 0:
            raise ValueError("keep_freq must be divisible by freq.")

    keep_steps: list[int] = attrs.field(factory=list)

    @keep_steps.validator
    def validate_keep_steps(
        self, attribute: "attrs.Attribute[list[int]]", value: list[int]
    ) -> None:
        if self.freq is None:
            if value:
                raise ValueError("keep_steps must be empty when freq is None.")
            return
        if value and not all(el % self.freq == 0 for el in value):
            raise ValueError("all elements of keep_steps must be divisible by freq.")

    save_model_freq: int | None = attrs.field(default=None)

    @save_model_freq.validator
    def validate_save_model_freq(
        self, attribute: "attrs.Attribute[int | None]", value: int | None
    ) -> None:
        if self.freq is None:
            if value is not None:
                raise ValueError("save_model_freq must be None when freq is None.")
            return
        if value is not None and value % self.freq != 0:
            raise ValueError("save_model_freq must be divisible by freq.")

    initial_load_strict: bool = True
    """
    Whether to enforce strict state dict key matching during initial checkpoint loading.
    """

    ignore_frozen_params: bool = False
    """
    Enable saving only trainable model parameters, i.e. parameters with
    ``requires_grad=True``.

    When enabled, the main training checkpoints store only
    trainable model weights, while optimizer state and other training states are
    still saved as usual. Such checkpoints are not self-sufficient for full model
    restoration and must be loaded on top of a base model specified via
    ``initial_load_path``.

    Persisted ``keep_freq`` checkpoints and the final consolidated checkpoint are
    still saved as full model checkpoints and are not affected by this option.
    """

    def build_checkpoint_manager(
        self,
        *,
        model: ModelWithModuleFqnToIndexMapping,
        optimizations_config: OptimizationsConfig[CompileConfig] | None = None,
        optimizers: Sequence[torch.optim.Optimizer],
        num_steps: int,
        states: dict[str, Stateful] | None = None,
        node_mesh: DeviceMesh | None = None,
        world_mesh: DeviceMesh | None = None,
    ) -> "CheckpointManager":
        return CheckpointManager(
            self,
            model=model,
            optimizations_config=optimizations_config,
            optimizers=optimizers,
            num_steps=num_steps,
            states=states,
            node_mesh=node_mesh,
            world_mesh=world_mesh,
        )


class CheckpointManager(CheckpointManagerProtocol):
    MODEL_KEY: str = "model"
    OPTIMIZER_KEY: str = "optimizer"

    def __init__(
        self,
        config: CheckpointManagerConfig,
        *,
        model: ModelWithModuleFqnToIndexMapping,
        optimizations_config: OptimizationsConfig[CompileConfig] | None = None,
        optimizers: Sequence[torch.optim.Optimizer],
        num_steps: int,
        states: dict[str, Any] | None = None,
        node_mesh: DeviceMesh | None = None,
        world_mesh: DeviceMesh | None = None,
    ) -> None:
        self.config = config
        self.node_mesh = node_mesh
        self.world_mesh = world_mesh
        self.num_steps = num_steps

        self.model = model
        self.optimizations_config = optimizations_config
        self.optimizers = list(optimizers)
        if not self.optimizers:
            raise ValueError("CheckpointManager requires at least one optimizer.")
        self.states = states if states is not None else {}

        if self.config.keep_latest_k is not None and (
            not dist.is_initialized() or dist.get_rank() == 0
        ):
            self._purge_queue = queue.Queue[pathlib.Path | YTPath | Terminate]()
            self._purge_thread = threading.Thread(
                target=purge_thread, args=(self._purge_queue,), daemon=True
            )
            self._purge_thread.start()

        # Async checkpoint related fields.
        if dist.is_initialized() and (
            config.async_mode in (AsyncMode.ASYNC, AsyncMode.ASYNC_WITH_PINNED_MEM)
        ):
            self._pg = dist.new_group(backend="gloo")
            async_process_executor._CHECKPOINT_PROCESS = (
                async_process_executor._AsyncCheckpointProcess(
                    pg_init_info=async_process_executor._ProcessGroupInitInfo(self._pg)
                )
            )
        self.stager: AsyncStager | None = None
        self.save_future: Future[Any] | None = None
        self._save_end_callback: Callable[[], None] | None = None
        self.staging_future: Future[Any] | None = None

        self._tmp_checkpoint_id = self.config.path.joinpath("tmp")

        logger.info(
            f"Checkpointing active. Checkpoints will be loaded from and saved to {self.config.path}."
        )

    def close(self) -> None:
        self.finish_save()
        if (
            self.config.keep_latest_k is not None
            and (not dist.is_initialized() or dist.get_rank() == 0)
            and self._purge_thread.is_alive()
        ):
            self._purge_queue.put(Terminate())
            self._purge_thread.join()
        if self.stager is not None:
            self.stager.close()
        if dist.is_initialized() and (
            self.config.async_mode in (AsyncMode.ASYNC, AsyncMode.ASYNC_WITH_PINNED_MEM)
        ):
            del async_process_executor._CHECKPOINT_PROCESS

    @overload
    def dcp_save(
        self,
        state_dict: dict[str, Any],
        checkpoint_id: pathlib.Path | YTPath,
        async_mode: Literal[AsyncMode.DISABLED] = ...,
        use_collectives: bool = ...,
    ) -> None: ...

    @overload
    def dcp_save(
        self,
        state_dict: dict[str, Any],
        checkpoint_id: pathlib.Path | YTPath,
        async_mode: Literal[AsyncMode.ASYNC] = ...,
        use_collectives: bool = ...,
    ) -> Future[Any]: ...

    @overload
    def dcp_save(
        self,
        state_dict: dict[str, Any],
        checkpoint_id: pathlib.Path | YTPath,
        async_mode: Literal[AsyncMode.ASYNC_WITH_PINNED_MEM] = ...,
        use_collectives: bool = ...,
    ) -> AsyncSaveResponse: ...

    @torch.no_grad()
    def dcp_save(
        self,
        state_dict: dict[str, Any],
        checkpoint_id: pathlib.Path | YTPath,
        async_mode: AsyncMode = AsyncMode.DISABLED,
        use_collectives: bool = True,
    ) -> Future[Any] | AsyncSaveResponse | None:
        """Save the checkpoint with dcp."""
        checkpoint_save_id = (
            None if isinstance(checkpoint_id, YTPath) else checkpoint_id
        )
        storage_writer = (
            YTFileSystemWriter(checkpoint_id)
            if isinstance(checkpoint_id, YTPath)
            else None
        )
        planner = (
            DefaultSavePlanner(dedup_save_to_lowest_rank=True, enable_plan_caching=True)
            if use_collectives
            else RankLocalSavePlanner()
        )
        ret: Future[Any] | AsyncSaveResponse | None = None
        if async_mode == AsyncMode.ASYNC:
            ret = dcp.state_dict_saver.async_save(
                state_dict,
                checkpoint_id=checkpoint_save_id,
                storage_writer=storage_writer,
                planner=planner,
                process_group=self._pg if dist.is_initialized() else None,
                async_checkpointer_type=AsyncCheckpointerType.PROCESS,
                use_collectives=use_collectives,
            )
        elif async_mode == AsyncMode.ASYNC_WITH_PINNED_MEM:
            if self.stager is None:
                self.stager = DefaultStager()
            ret = dcp.state_dict_saver.async_save(
                state_dict,
                checkpoint_id=checkpoint_save_id,
                storage_writer=storage_writer,
                planner=planner,
                process_group=self._pg if dist.is_initialized() else None,
                async_checkpointer_type=AsyncCheckpointerType.PROCESS,
                async_stager=self.stager,
                use_collectives=use_collectives,
            )
        else:
            ret = dcp.state_dict_saver.save(
                state_dict,
                checkpoint_id=checkpoint_save_id,
                storage_writer=storage_writer,
                planner=planner,
                use_collectives=use_collectives,
            )
        return ret

    def dcp_load(
        self,
        state_dict: dict[str, Any],
        checkpoint_id: pathlib.Path | YTPath,
        from_consolidated: bool = False,
        strict_load: bool = True,
    ) -> None:
        """Load the checkpoint with dcp."""
        storage_reader: StorageReader
        with contextlib.ExitStack() as stack:
            if from_consolidated:
                if isinstance(checkpoint_id, YTPath):
                    path = stack.enter_context(
                        temp_local_yt_dir(checkpoint_id, node_mesh=self.node_mesh)
                    )
                else:
                    path = str(checkpoint_id)
                storage_reader = HuggingFaceCheckpointReader(path)
                if any(
                    isinstance(tensor, ShardedTensor) for tensor in state_dict.values()
                ):
                    state_dict = expand_hf_embedding_shards(
                        state_dict, storage_reader.read_metadata().state_dict_metadata
                    )
                # Show warning on missing keys
                if not strict_load:
                    state_dict_metadata = (
                        storage_reader.read_metadata().state_dict_metadata
                    )
                    for key in state_dict:
                        if key not in state_dict_metadata:
                            logger.warning(f"Key {key} not found in stored checkpoint")
            else:
                storage_reader = (
                    YTFileSystemReader(checkpoint_id)
                    if isinstance(checkpoint_id, YTPath)
                    else WorldSizeCheckingReader(checkpoint_id)
                )
            dcp.state_dict_loader.load(
                state_dict,
                storage_reader=storage_reader,
                planner=DefaultLoadPlanner(allow_partial_load=not strict_load),
            )

    def _consolidate(
        self, load_dir: pathlib.Path | YTPath, save_dir: pathlib.Path | YTPath
    ) -> None:
        load_hf, load_hf_format = parse_checkpoint_format(self.config.save_model_format)
        hf, hf_format = parse_checkpoint_format(
            self.config.save_consolidated_model_format
        )
        convert_model_checkpoint(
            load_dir=load_dir,
            load_hf=load_hf,
            load_hf_format=load_hf_format,
            save_dir=save_dir,
            hf=hf,
            hf_format=hf_format,
            model_config=self.model.config,
            optimizations_config=self.optimizations_config,
            dtype=self.config.save_model_dtype,
            bos_token_id=self.config.hf_export.bos_token_id,
            eos_token_id=self.config.hf_export.eos_token_id,
            distributed=dist.is_initialized(),
            node_mesh=self.node_mesh,
        )

    @torch.no_grad()
    def save(  # noqa: PLR0912, PLR0915
        self,
        curr_step: int,
        start_callback: Callable[[], None] | None = None,
        end_callback: Callable[[], None] | None = None,
        *,
        force: bool = False,
    ) -> None:
        self.finish_save()
        if start_callback:
            start_callback()
        checkpoint_id = self._create_checkpoint_id(curr_step)
        logger.info(f"Saving checkpoint to {checkpoint_id}.")
        last_step = curr_step == self.num_steps
        save_model = (
            self.config.save_model_freq is not None
            and curr_step % self.config.save_model_freq == 0
        ) or last_step
        async_mode = (
            self.config.async_mode
            if not save_model and not last_step
            else AsyncMode.DISABLED
        )
        model_state_dict = cast(
            "dict[str, torch.Tensor]",
            get_model_state_dict(
                self.model,
                options=StateDictOptions(
                    ignore_frozen_params=self.config.ignore_frozen_params
                ),
            ),
        )
        state_dict = {
            self.MODEL_KEY: model_state_dict,
            self.OPTIMIZER_KEY: get_optimizer_state_dict(
                self.model,
                self.optimizers,
                options=StateDictOptions(flatten_optimizer_state_dict=True),
            ),
            **self.states,
        }
        if self._tmp_checkpoint_id.exists() and (
            not dist.is_initialized() or dist.get_rank() == 0
        ):
            rmtree(self._tmp_checkpoint_id)
        if dist.is_initialized():
            dist.barrier()
        if async_mode == AsyncMode.ASYNC_WITH_PINNED_MEM:
            result = self.dcp_save(
                state_dict,
                checkpoint_id=self._tmp_checkpoint_id,
                async_mode=async_mode,
                use_collectives=self.config.use_collectives,
            )
            self.save_future = result.upload_completion
            self.staging_future = result.staging_completion
            self._saved_checkpoint_id = checkpoint_id
        elif async_mode == AsyncMode.ASYNC:
            self.save_future = self.dcp_save(
                state_dict,
                checkpoint_id=self._tmp_checkpoint_id,
                async_mode=async_mode,
                use_collectives=self.config.use_collectives,
            )
            self._saved_checkpoint_id = checkpoint_id
        else:
            self.dcp_save(
                state_dict,
                checkpoint_id=self._tmp_checkpoint_id,
                async_mode=async_mode,
                use_collectives=self.config.use_collectives,
            )
        if save_model:
            logger.info(
                f"Saving model checkpoint to {checkpoint_id.joinpath('model')}."
            )
            if self.config.ignore_frozen_params:
                # Always save full model for "keep" and last steps
                model_state_dict = cast(
                    "dict[str, torch.Tensor]", get_model_state_dict(self.model)
                )
            save_dtypes = get_checkpoint_save_dtypes(
                cast("torch.nn.Module", self.model),
                model_state_dict,
                TORCH_DTYPE_MAP[self.config.save_model_dtype],
            )
            hf, hf_format = parse_checkpoint_format(self.config.save_model_format)
            if hf:
                assert isinstance(self.model, torch.nn.Module)
                local_embeddings, hf_embedding_views = hf_row_sharded_embedding_views(
                    self.model,
                    model_state_dict,
                    hf_format=hf_format,
                    save_dtypes=save_dtypes,
                )
            else:
                local_embeddings, hf_embedding_views = {}, {}
            if hf is not None:
                model_state_dict = to_canonical(
                    model_state_dict,
                    model=self.model,
                    mesh=self.world_mesh,
                    hf=hf,
                    hf_format=hf_format,
                    on_cpu=self.config.change_format_on_cpu,
                    exclude_fqns=local_embeddings,
                    save_dtypes=save_dtypes,
                )
            else:
                model_state_dict = {
                    fqn: tensor.to(save_dtypes[fqn])
                    for fqn, tensor in model_state_dict.items()
                }
            model_state_dict.update(hf_embedding_views)
            self.dcp_save(
                model_state_dict,
                checkpoint_id=self._tmp_checkpoint_id.joinpath("model"),
                use_collectives=self.config.use_collectives,
            )
        if last_step and self.config.save_consolidated_model:
            logger.info(
                f"Saving consolidated model checkpoint to "
                f"{checkpoint_id.joinpath('consolidated')}."
            )
            self._consolidate(
                load_dir=self._tmp_checkpoint_id.joinpath("model"),
                save_dir=self._tmp_checkpoint_id.joinpath("consolidated"),
            )
            logger.info(
                f"Finished consolidating model checkpoint to "
                f"{checkpoint_id.joinpath('consolidated')}."
            )
        if async_mode == AsyncMode.DISABLED:
            if dist.is_initialized():
                dist.barrier()
            if not dist.is_initialized() or dist.get_rank() == 0:
                self._tmp_checkpoint_id.rename(checkpoint_id)  # type: ignore[arg-type]
            if dist.is_initialized():
                dist.barrier()
            self._purge_stale_checkpoints(last_step=last_step)
            if dist.is_initialized():
                dist.barrier()
            if end_callback is not None:
                end_callback()
        else:
            # The upload future only covers the temporary directory. Report
            # progress once finish_save() has committed the checkpoint.
            self._save_end_callback = end_callback

    def should_save(self, curr_step: int) -> bool:
        return (
            (curr_step == 1 and self.config.save_first_step)
            or (self.config.freq is not None and curr_step % self.config.freq == 0)
            or (curr_step == self.num_steps and self.config.save_last_step)
        )

    def _filter_initial_load_state_dict[ValueT](
        self, state_dict: dict[str, ValueT]
    ) -> dict[str, ValueT]:
        """Hook for subclasses to exclude keys from the initial model load.

        Override to drop keys whose shapes differ from the base checkpoint
        (e.g. adapters that replace existing modules with a different shape).
        """
        return state_dict

    @torch.no_grad()
    def load(self, step: int | None = None) -> bool:  # noqa: PLR0912
        """Load the checkpoint for the given step.

        This function will load the checkpoint for the given step. If ``step``
        is None, it will load the latest checkpoint. If the checkpoint does not
        exist, it will return False and load nothing.

        Args:
            step (int, optional): The step to load the checkpoint for. Defaults to None.

        Returns:
            bool: Whether a full checkpoint was loaded.
                  False if the checkpoint does not exist or a model-only checkpoint was loaded.
        """
        step = self._find_load_step() if step is None else step
        checkpoint_load = step is not None
        initial_load = self.config.initial_load_path is not None and (
            step is None or self.config.ignore_frozen_params
        )
        if initial_load:
            assert self.config.initial_load_path is not None
            if not self.config.initial_load_path.exists():
                raise ValueError(
                    f"Initial load path {self.config.initial_load_path} is specified"
                    ", but does not exist."
                )
            logger.info(
                f"Loading initial checkpoint from {self.config.initial_load_path}."
            )
            model_state_dict = cast(
                "dict[str, torch.Tensor]", get_model_state_dict(self.model)
            )
            if self.config.initial_load_model_only:
                model_state_dict = self._filter_initial_load_state_dict(
                    model_state_dict
                )
            hf, hf_format = parse_checkpoint_format(
                self.config.initial_load_model_format
            )
            if hf:
                assert isinstance(self.model, torch.nn.Module)
                local_embeddings, hf_embedding_views = hf_row_sharded_embedding_views(
                    self.model,
                    model_state_dict,
                    hf_format=hf_format,
                )
            else:
                local_embeddings, hf_embedding_views = {}, {}
            if not self.config.initial_load_model_only:
                optimizer_state_dict = get_optimizer_state_dict(
                    self.model,
                    self.optimizers,
                    options=StateDictOptions(flatten_optimizer_state_dict=True),
                )
                state_dict = {
                    self.MODEL_KEY: model_state_dict,
                    self.OPTIMIZER_KEY: optimizer_state_dict,
                    **self.states,
                }
            if hf is not None:
                model_state_dict = to_canonical(
                    model_state_dict,
                    model=self.model,
                    mesh=self.world_mesh,
                    hf=hf,
                    hf_format=hf_format,
                    on_cpu=self.config.change_format_on_cpu,
                    exclude_fqns=local_embeddings,
                )
            model_state_dict.update(hf_embedding_views)
            if (
                initial_load_model_prefix_changes
                := self.config.initial_load_model_prefix_changes
            ) is not None:
                model_state_dict = {
                    f"{f'{change}.' if change else ''}{k.removeprefix(f'{prefix}.') if prefix else k}": v
                    for k, v in model_state_dict.items()
                    for prefix, change in initial_load_model_prefix_changes.items()
                    if not prefix or k.startswith(f"{prefix}.")
                }
            if not self.config.initial_load_model_only:
                state_dict[self.MODEL_KEY] = model_state_dict
            self.dcp_load(
                model_state_dict if self.config.initial_load_model_only else state_dict,
                checkpoint_id=self.config.initial_load_path,
                from_consolidated=self.config.initial_load_from_consolidated,
                strict_load=self.config.initial_load_strict,
            )
            if (
                initial_load_model_prefix_changes
                := self.config.initial_load_model_prefix_changes
            ) is not None:
                model_state_dict = {
                    f"{f'{prefix}.' if prefix else ''}{k.removeprefix(f'{change}.') if change else k}": v
                    for k, v in model_state_dict.items()
                    for prefix, change in initial_load_model_prefix_changes.items()
                    if not change or k.startswith(f"{change}.")
                }
            if hf is not None:
                model_state_dict = from_canonical(
                    model_state_dict,
                    model=self.model,
                    mesh=self.world_mesh,
                    hf=hf,
                    hf_format=hf_format,
                    on_cpu=self.config.change_format_on_cpu,
                    exclude_fqns=hf_embedding_views,
                    consume=True,
                )
            model_state_dict.update(local_embeddings)
            if self.config.initial_load_model_only:
                set_model_state_dict(
                    self.model,
                    model_state_dict,  # type: ignore[arg-type]
                    options=StateDictOptions(strict=False),
                )
            else:
                set_model_state_dict(self.model, model_state_dict)  # type: ignore[arg-type]
                set_optimizer_state_dict(
                    self.model,
                    self.optimizers,
                    optimizer_state_dict,
                    options=StateDictOptions(flatten_optimizer_state_dict=True),
                )
        if checkpoint_load:
            assert step is not None
            checkpoint_id = self._create_checkpoint_id(step)
            if not checkpoint_id.exists():
                raise FileNotFoundError(
                    f"Checkpoint dir {checkpoint_id} not found when loading step {step}."
                )
            logger.info(f"Loading checkpoint from {checkpoint_id}.")
            state_dict = {
                self.MODEL_KEY: get_model_state_dict(
                    self.model,
                    options=StateDictOptions(
                        ignore_frozen_params=self.config.ignore_frozen_params
                    ),
                ),
                self.OPTIMIZER_KEY: get_optimizer_state_dict(
                    self.model,
                    self.optimizers,
                    options=StateDictOptions(flatten_optimizer_state_dict=True),
                ),
                **self.states,
            }
            self.dcp_load(
                state_dict,
                checkpoint_id=checkpoint_id,
                from_consolidated=False,
                strict_load=True,
            )
            set_model_state_dict(
                self.model,
                state_dict[self.MODEL_KEY],
                options=StateDictOptions(strict=not self.config.ignore_frozen_params),
            )
            set_optimizer_state_dict(
                self.model,
                self.optimizers,
                state_dict[self.OPTIMIZER_KEY],
                options=StateDictOptions(flatten_optimizer_state_dict=True),
            )
            GarbageCollector.collect("GC collection for checkpoint loading.")
        return checkpoint_load or (
            initial_load and not self.config.initial_load_model_only
        )

    def wait_for_staging(self) -> None:
        """Wait for staging to finish if it is enabled.

        This function will wait for staging to finish. Staging is only enabled
        with ``async_checkpoint_with_pinned_memory``.
        """
        if self.staging_future is None:
            return
        self.staging_future.result()
        self.staging_future = None

    def _find_load_step(self) -> int | None:
        if not self.config.path.exists():
            return None
        steps: list[int] = []
        for path in self.config.path.iterdir():
            match = re.search(r"step-(\d+)", path.name)
            if match is not None:
                steps.append(int(match.group(1)))
        return max(steps, default=None)

    def _create_checkpoint_id(self, step: int) -> pathlib.Path | YTPath:
        return self.config.path.joinpath(f"step-{step}")

    def finish_save(self) -> None:
        if self.save_future is None:
            return
        self.save_future.result()
        self.save_future = None
        if dist.is_initialized():
            dist.barrier()
        if not dist.is_initialized() or dist.get_rank() == 0:
            self._tmp_checkpoint_id.rename(self._saved_checkpoint_id)  # type: ignore[arg-type]
        if dist.is_initialized():
            dist.barrier()
        self._purge_stale_checkpoints()
        if dist.is_initialized():
            dist.barrier()
        end_callback, self._save_end_callback = self._save_end_callback, None
        if end_callback is not None:
            end_callback()

    def maybe_finish_save(self) -> None:
        if self.save_future is None:
            return
        if not torch.distributed.is_initialized() or (
            all_reduce(
                torch.tensor(
                    int(self.save_future.done()), dtype=torch.int32, device=device_type
                ),
                reduceOp="min",
                group=cast("DeviceMesh", self.world_mesh),
            ).item()
            == 1
        ):
            self.finish_save()

    def _purge_stale_checkpoints(self, *, last_step: bool = False) -> None:
        if (
            self.config.keep_latest_k is not None
            and self.config.path.exists()
            and (not dist.is_initialized() or dist.get_rank() == 0)
        ):
            step_to_path = {
                int(match.group(1)): path
                for path in self.config.path.iterdir()
                if (match := re.search(r"step-(\d+)", path.name)) is not None
            }
            for step in sorted(step_to_path, reverse=True)[
                self.config.keep_latest_k if not last_step else 1 :
            ]:
                if step in self.config.keep_steps or (
                    self.config.keep_freq is not None
                    and step % self.config.keep_freq == 0
                ):
                    continue
                self._purge_queue.put(step_to_path[step])


def rmtree(path: pathlib.Path | YTPath, ignore_errors: bool = False) -> None:
    if isinstance(path, YTPath):
        path.rmtree(ignore_errors=ignore_errors)
    else:
        shutil.rmtree(path, ignore_errors=ignore_errors)


class DefaultLoadPlanner(DCPDefaultLoadPlanner):
    def create_local_plan(self) -> LoadPlan:
        assert self.metadata is not None
        if self.flatten_state_dict:
            # To support checkpoints that are saved before v2.4, we have to
            # differentiate if the missing keys are due to old checkpoints.
            # The contracts are:
            # 1. There are 3 cases when we found a missing key.
            #    1.1 Actual missing key, but allow_partial_load is False
            #    1.2 Actual missing key, but allow_partial load is True
            #    1.3 Old checkpoint, but allow_partial_load is False
            #    1.4 Old checkpoint, but allow_partial_load is True
            # 2. If we found a missing key, we first convert the keys back to
            #    the key format of v2.3
            # 3. If the previous missing keys are in the v2.3 keys, we assume
            #    this is a old checkpoint.
            # 4. Pass the state_dict to `create_default_local_load_plan()`,
            #    which has the logic to check missing for allow_partial_load.
            # So for 1.2 and 1.4 cases, we delegate allow_partial_load check to
            # `create_default_local_load_plan()`. The logic here is to determine
            # whether the checkpoint belong to 2.3 (or before) or 2.4 (or after).
            current_keys = set(self.state_dict.keys())
            load_keys = set(self.metadata.state_dict_metadata.keys())
            missing_keys = load_keys - current_keys
            if missing_keys:
                _version._derived_version = "2_3"
                old_state_dict, old_mappings = flatten_state_dict(
                    self.original_state_dict
                )
                old_keys = set(old_state_dict.keys())
                if old_keys & missing_keys:
                    self.state_dict, self.mappings = old_state_dict, old_mappings
                # _derived_version is only used by flatten_state_dict now.
                # Set it back to None so that later we can save to a new version.
                _version._derived_version = None

        return create_default_to_flattened_local_load_plan(
            self.state_dict, self.metadata, not self.allow_partial_load
        )


def create_default_to_flattened_local_load_plan(
    state_dict: dict[str, Any], metadata: Metadata, strict: bool = True
) -> LoadPlan:
    requests = []
    """
    Create the ``LoadPlan`` used by DefaultLoadPlanner.

    It produces one read item per value in ``state_dict`` using the metadata in ``metadata``.

    The default behavior is to match key exactly between state_dict and metadata.
    It handles resharding by issuing multiple read requests against storage in order to match
    load requirements.
    """

    for fqn, obj in state_dict.items():
        # ignore state_dict keys which do not exist in `state_dict` if strict=False
        if fqn not in metadata.state_dict_metadata:
            if strict or fqn.startswith("trainer."):
                hint = (
                    " Per-rank logger state requires the same world_size and logger configuration."
                    if fqn.startswith("trainer.metrics_processor.rank_")
                    else ""
                )
                raise RuntimeError(
                    f"Missing key in checkpoint state_dict: {fqn}.{hint}"
                )
            else:
                continue

        md = metadata.state_dict_metadata[fqn]
        if (
            isinstance(md, TensorStorageMetadata)
            and getattr(obj, "size", None) is not None
            and md.size != obj.size()
            and md.size != torch.Size((reduce(mul, obj.size(), 1),))
        ):
            raise ValueError(
                f"Size mismatch between saved {md.size} and current: {obj.size()} for {fqn}",
            )
        # Since DTensor supports submesh, adding extra check to ensure _create_read_items()
        # gets called only when the current rank is part of the mesh for the corresponding DTensor.
        if isinstance(obj, DTensor):
            if obj.device_mesh.get_coordinate() is not None:
                requests += _create_read_items(fqn, md, obj)
        else:
            requests += _create_read_items(fqn, md, obj)

    return LoadPlan(requests)
