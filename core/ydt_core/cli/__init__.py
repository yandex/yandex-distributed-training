import sys
from collections.abc import Iterable, Sequence
from typing import Any

import attrs
import cattrs
import tyro

from ydt_core.logging import init_logger
from ydt_core.yaml_utils import yaml_load_strict


def parse_command(
    choices: Iterable[str], args: Sequence[str]
) -> tuple[str, Sequence[str]]:
    # Let the selected command handle its own --help and options.
    command = tyro.cli(tyro.extras.literal_type_from_choices(choices), args=args[:1])
    return command, args[1:]


@attrs.define(slots=False)
class ConfigFilesConfig:
    fqn_to_config_path: dict[str, str] = attrs.field(factory=dict)
    """Load YAML for a config field (use "" for the root). Add --help after
    loading the files to see the available overrides for the selected types."""


def cli[ConfigT: attrs.AttrsInstance](
    f: type[ConfigT], default: ConfigT | None = None, args: Sequence[str] = sys.argv[1:]
) -> ConfigT:
    init_logger()
    default = default if default is not None else f()
    default, args = _load_config_overrides_files(f, default, args)
    return tyro.cli(
        f,
        args=args,
        default=default,
        config=(tyro.conf.AvoidSubcommands,),
    )


def _load_config_overrides_files[ConfigT: attrs.AttrsInstance](
    cls: type[ConfigT], default: ConfigT, args: Sequence[str]
) -> tuple[ConfigT, list[str]]:
    args_list = list(args) if args is not None else []
    help_in_args = "--help" in args_list
    if help_in_args:
        args_list.remove("--help")
    config_files_config, args_list = tyro.cli(
        ConfigFilesConfig,
        args=args_list,
        return_unknown_args=True,
    )
    if help_in_args:
        args_list.append("--help")
    for fqn, config_path in config_files_config.fqn_to_config_path.items():
        overrides = yaml_load_strict(config_path)
        default = load_config_overrides(
            default, cls, overrides, prefix=fqn.split(".") if fqn != "" else []
        )
        assert isinstance(default, cls)
    return default, args_list


def load_config_overrides[DefaultT](
    default: DefaultT,
    field_type: type[DefaultT],
    overrides: Any,
    prefix: list[str] | None = None,
) -> DefaultT:
    if prefix is not None and len(prefix) > 0:
        assert attrs.has(type(default))
        return attrs.evolve(
            default,  # type: ignore[misc]
            **{
                prefix[0]: load_config_overrides(
                    getattr(default, prefix[0]),
                    attrs.fields_dict(type(default))[prefix[0]].type,  # type: ignore[arg-type]
                    overrides,
                    prefix=prefix[1:],
                ),
            },
        )
    elif (
        isinstance(overrides, dict)
        and attrs.has(type(default))
        and "type" not in overrides
    ):
        return attrs.evolve(
            default,  # type: ignore[misc]
            **{
                key: load_config_overrides(
                    getattr(default, key),
                    attrs.fields_dict(type(default))[key].type,  # type: ignore[arg-type]
                    value,
                )
                for key, value in overrides.items()
            },
        )
    try:
        return cattrs.structure(overrides, field_type)
    except Exception as e:
        raise RuntimeError(
            f"Failed to structure config overrides {overrides} as {field_type}."
        ) from e


def load_obj_from_config[DefaultT](
    obj_type: type[DefaultT],
    config_path: str,
    default: DefaultT | None = None,
) -> DefaultT:
    default = default if default is not None else obj_type()
    overrides = yaml_load_strict(config_path)
    default = load_config_overrides(default, obj_type, overrides)
    assert isinstance(default, obj_type)
    return default
