import logging
import sys
from collections.abc import Callable, Collection, Sequence
from importlib.metadata import EntryPoint, entry_points
from typing import Any, Literal, Protocol, runtime_checkable

import attrs
import cattrs
import torch
import tyro
import yaml

from ydt_core.cli import ConfigFilesConfig, cli, parse_command

logger = logging.getLogger(__name__)


@runtime_checkable
class CallableWithClose(Protocol):
    def __call__(self) -> Any: ...
    def close(self) -> None: ...


class ConfigOfCallable[ResultT](attrs.AttrsInstance, Protocol):
    def build_callable(self) -> Callable[[], ResultT]: ...


def _command_plugins(builtin: Collection[str]) -> dict[str, EntryPoint]:
    plugins: dict[str, EntryPoint] = {}
    for ep in entry_points(group="ydt.cli.commands"):
        if ep.name in builtin or ep.name in plugins:
            raise ValueError(f"Duplicate CLI command {ep.name!r}")
        plugins[ep.name] = ep
    return plugins


class EntrypointCli[ConfigT: ConfigOfCallable[Any]]:
    """Dispatch local commands and installed `ydt.cli.commands` entry points.

    An entry point names a command and loads a function taking this CLI and
    the remaining arguments. Use `app.parse_config(args)` for YAML and overrides.
    """

    def __init__(
        self,
        *,
        packages: tuple[str, *tuple[str, ...]] | Literal["all"] | None = None,
        extras: tuple[str, ...] | Literal["all"] | None = None,
        entrypoint: str,
        entrypoint_args: tuple[str, ...] = (),
        config_cls: type[ConfigT],
        default: ConfigT | None = None,
    ):
        self.packages = packages
        self.extras = extras
        self.entrypoint = entrypoint
        self.entrypoint_args = entrypoint_args
        self.config_cls = config_cls
        self.default = default

    def __call__(self, args: Sequence[str] = sys.argv[1:]) -> None:
        builtin = {"config": self.config, "run": self.run}
        plugins = _command_plugins(builtin)
        command, args = parse_command([*builtin, *sorted(plugins)], args)
        if command in builtin:
            builtin[command](args)
        else:
            handler = plugins[command].load()
            handler(self, args)

    def parse_config(self, args: Sequence[str]) -> ConfigT:
        # Some nested types only become known after loading the YAML defaults.
        if len(args) == 1 and args[0] in ("-h", "--help"):
            tyro.cli(ConfigFilesConfig, args=args)
        return cli(self.config_cls, default=self.default, args=args)

    def config(self, args: Sequence[str] = sys.argv[1:]) -> None:
        config = self.parse_config(args)
        print(yaml.safe_dump(cattrs.unstructure(config), sort_keys=False))

    def run(self, args: Sequence[str] = sys.argv[1:]) -> None:
        config = self.parse_config(args)
        callable_ = config.build_callable()
        interrupted = self._call_config_callable(callable_)
        if isinstance(callable_, CallableWithClose):
            callable_.close()
        # In case of successful finish, let's sync all ranks then exit for consistent state of program
        # In case of error, failed rank will tear down everything, no need to sync all ranks (can lead to deadlock)
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
            torch.distributed.destroy_process_group()
            logger.info("Process group destroyed.")
        if interrupted:
            raise InterruptedError("Interrupted")

    def _call_config_callable(self, callable_: Callable[[], Any]) -> bool:
        callable_()
        return False
