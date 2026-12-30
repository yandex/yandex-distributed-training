import abc
import pathlib
from collections.abc import Callable, Sequence
from typing import ClassVar, Generic, Protocol, TypeVar, cast

import attrs
import torch
import tyro
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.device_mesh import DeviceMesh

from ydt_core.adapters import ModelWithModuleFqnToIndexMapping
from ydt_core.compile import CompileConfig
from ydt_core.nn.modules import replace_if_missing
from ydt_core.optimizations import OptimizationsConfig
from ydt_core.registry import ConfigRegistry
from ydt_core.yt import YTConfig, YTPath


def fill_checkpoint_path_yt_config[T: pathlib.Path | YTPath](
    path: T, self: "CheckpointManagerConfigBase[CheckpointManagerProtocol]"
) -> T:
    if (
        not isinstance(path, YTPath)
        or self.yt_config is tyro.constructors.MISSING_NONPROP
    ):
        return path
    return cast("T", replace_if_missing(path, yt_config=self.yt_config))


@attrs.define
class HFExportConfig:
    bos_token_id: int | None = attrs.field(
        default=None, validator=attrs.validators.optional(attrs.validators.ge(0))
    )
    """BOS token ID written to the exported HF config."""
    eos_token_id: int | None = attrs.field(
        default=None, validator=attrs.validators.optional(attrs.validators.ge(0))
    )
    """EOS token ID written to the exported HF config."""


ManagerT_co = TypeVar("ManagerT_co", bound="CheckpointManagerProtocol", covariant=True)


@attrs.define(slots=False)
class CheckpointManagerConfigBase(abc.ABC, Generic[ManagerT_co]):  # noqa: UP046
    type: ClassVar[str]

    yt_config: YTConfig | None = tyro.constructors.MISSING_NONPROP

    path: pathlib.Path | YTPath = attrs.field(
        default=tyro.constructors.MISSING_NONPROP,
        converter=attrs.Converter(fill_checkpoint_path_yt_config, takes_self=True),  # type: ignore[misc, call-overload]
    )
    """The folder to store the checkpoints in."""

    freq: int | None = attrs.field(
        default=None, validator=attrs.validators.optional(attrs.validators.gt(0))
    )
    """Checkpointing interval in steps. None disables checkpointing."""

    save_first_step: bool = False
    """
    Enable the checkpoint save at first step. This will save a checkpoint
    immediately after the first step to ensure checkpointing functions
    correctly. This is useful when running on a new cluster or storage to verify
    checkpointing without waiting for many steps or checkpointing too
    frequently.
    """

    save_last_step: bool = True

    hf_export: HFExportConfig = attrs.field(factory=HFExportConfig)
    """Metadata for HF checkpoint exports."""

    @abc.abstractmethod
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
    ) -> ManagerT_co: ...


class CheckpointManagerProtocol(Protocol):
    def load(self, step: int | None = None) -> bool: ...

    def wait_for_staging(self) -> None: ...

    def should_save(self, curr_step: int) -> bool: ...

    def save(
        self,
        curr_step: int,
        start_callback: Callable[[], None] | None = None,
        end_callback: Callable[[], None] | None = None,
        *,
        force: bool = False,
    ) -> None:
        """With force=True, bypass adaptive scheduling and upload skipping."""
        ...

    def finish_save(self) -> None: ...

    def maybe_finish_save(self) -> None: ...

    def close(self) -> None: ...


checkpoint_registry = ConfigRegistry[
    CheckpointManagerConfigBase[CheckpointManagerProtocol]
](
    CheckpointManagerConfigBase,  # type: ignore[type-abstract]
    entry_point_group="ydt.checkpoints",
)
