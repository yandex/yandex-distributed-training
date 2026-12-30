from collections.abc import Callable, Mapping
from functools import cached_property, partial, reduce
from importlib.metadata import entry_points
from inspect import isabstract
from operator import or_
from types import MappingProxyType
from typing import Any, TypeAliasType, overload

import attrs
import cattrs
import tyro
from tyro._strings import subparser_name_from_type


def _load_plugins(group: str) -> None:
    for ep in sorted(entry_points(group=group), key=lambda ep: (ep.name, ep.value)):
        try:
            if ep.attr is not None:
                raise TypeError(f"Expected a module entry point, got {ep.value!r}")
            ep.load()
        except Exception as error:
            error.add_note(f"Loading {ep.group} plugin {ep.name!r} ({ep.value})")
            raise


class Registry[T]:
    """Register objects directly or with a decorator, with one optional default.

    Entry points name modules that register their objects on import. Reading
    entries or default loads the group. Registration itself never loads plugins.
    A plugin must not read its own registry during loading. If loading fails,
    all subsequent reads raise the same error.
    """

    def __init__(self, *, entry_point_group: str | None = None) -> None:
        self._group = entry_point_group
        self._entries: dict[str, T] = {}
        self._default: str | None = None
        self._loading = False
        self._load_error: Exception | None = None

    @cached_property
    def entries(self) -> Mapping[str, T]:
        if self._load_error is not None:
            raise self._load_error.with_traceback(None)
        if self._loading:
            raise RuntimeError(f"Circular plugin initialization for {self._group}")
        if self._group is not None:
            self._loading = True
            try:
                _load_plugins(self._group)
            except Exception as error:
                # Imported submodules stay cached, so retrying cannot replay registrations.
                self._load_error = error
                raise
            finally:
                self._loading = False
        return MappingProxyType(self._entries)

    @property
    def default(self) -> T | None:
        entries = self.entries  # Load plugin defaults before consulting _default.
        return entries[self._default] if self._default is not None else None

    @overload
    def register(self, value: T, *, default: bool = False) -> T: ...

    @overload
    def register(self, *, default: bool = False) -> Callable[[T], T]: ...

    def register(
        self, value: T | None = None, *, default: bool = False
    ) -> T | Callable[[T], T]:
        if value is None:
            return partial(self.register, default=default)
        tag = self._tag(value)
        if tag in self._entries:
            raise ValueError(f"Duplicate registration for {tag!r}")
        if default:
            if self._default is not None:
                raise ValueError(
                    f"Default for {self._group or type(self).__name__} is already set"
                )
            self._default = tag
        self._entries[tag] = value
        return value

    def _tag(self, value: T) -> str:
        return str(getattr(value, "__name__", type(value).__name__))


def _config_tag(cls: type) -> str:
    if not attrs.has(cls) or isabstract(cls):
        raise TypeError(f"Expected a concrete attrs config, got {cls.__name__}")
    tag = getattr(cls, "type", None)
    if not isinstance(tag, str) or not tag or "type" in attrs.fields_dict(cls):
        raise ValueError(f"{cls.__name__} must define a non-empty ClassVar 'type'")
    return tag


class ConfigRegistry[T](Registry[type[T]]):
    """Register concrete attrs configs for tagged YAML and tyro CLI choices.

    Each config must inherit from the registry's base and define a unique
    `type: ClassVar[str]` tag. Register a class directly or put
    `@registry.register` above `@attrs.define` and import its module before
    parsing configs. Use `@registry.register(default=True)` or pass
    `default=True` in a direct call to accept input without a `type` field.

        registry = ConfigRegistry(BaseConfig, entry_point_group="myapp.configs")
        registry.register(LocalConfig, default=True)
        type Config = Annotated[BaseConfig, registry.tyro_arg()]
        registry.configure(Config)

    Use the alias for fields, including in containers such as `list[Config]`.
    cattrs reads and writes the `type` tag through hooks on this alias.
    tyro builds a union of registered classes when it constructs the parser.
    Static type checkers see the base class.

    An optional entry point group lets installed packages contribute configs.
    Each entry names a module whose decorators register its classes on import.

        [project.entry-points."myapp.configs"]
        extra = "my_plugin.configs"

    The first read of `registry.configs` imports the group. If an import
    fails, subsequent reads report the failing entry point without retrying.
    """

    def __init__(self, base: type[T], *, entry_point_group: str | None = None) -> None:
        super().__init__(entry_point_group=entry_point_group)
        self._base = base

    @property
    def configs(self) -> Mapping[str, type[T]]:
        return self.entries

    def _tag(self, value: type[T]) -> str:
        if not issubclass(value, self._base):
            raise TypeError(f"Expected a subclass of {self._base.__name__}")
        tag = _config_tag(value)
        # A non-empty prefix makes tyro normalize underscores in nested subcommands.
        name = subparser_name_from_type("config", value)
        for other_tag, other in self._entries.items():
            if tag != other_tag and subparser_name_from_type("config", other) == name:
                raise ValueError(
                    f"Conflicting CLI config names: {other.__name__} and {value.__name__}"
                )
        return tag

    def build_default(self) -> T | None:
        """Create a fresh default config for an attrs field factory."""
        cls = self.default
        return cls() if cls is not None else None

    def resolve(self, tag: str) -> type[T]:
        if tag not in self.configs:
            raise ValueError(
                f"Unknown {self._base.__name__} tag {tag!r}. "
                f"Available tags: {', '.join(self.configs)}"
            )
        return self.configs[tag]

    def get_tag(self, cls: type[T]) -> str:
        tag = getattr(cls, "type", None)
        if not isinstance(tag, str) or self.configs.get(tag) is not cls:
            raise ValueError(f"Unregistered {self._base.__name__}: {cls.__name__}")
        return tag

    def tyro_arg(self, *, optional: bool = False) -> object:
        def choices() -> Any:
            if not self.configs:
                if optional:
                    return type(None)
                raise ValueError(f"No registered configs for {self._base.__name__}")
            variants = reduce(or_, self.configs.values())
            return variants | None if optional else variants

        return tyro.conf.arg(constructor_factory=choices)

    def configure(
        self,
        alias: TypeAliasType,
        converter: cattrs.Converter = cattrs.global_converter,
    ) -> None:
        """Bind hooks to the alias so registries can share a base class."""

        def structure(active: cattrs.Converter, data: Any, _: Any) -> T:
            if not isinstance(data, dict):
                raise ValueError(f"Expected a mapping for {self._base.__name__}")
            fields = data.copy()
            if "type" not in fields and (default := self.default) is not None:
                return active.structure(fields, default)
            tag = fields.pop("type", None)
            if not isinstance(tag, str):
                raise ValueError(f"Expected a string 'type' for {self._base.__name__}")
            return active.structure(fields, self.resolve(tag))

        def unstructure(active: cattrs.Converter, config: T) -> dict[str, Any]:
            return {"type": self.get_tag(type(config)), **active.unstructure(config)}

        # Trainer saves configs with a copy of the converter that includes defaults.
        converter.register_structure_hook_factory(
            lambda t: t is alias, lambda _, active: partial(structure, active)
        )
        converter.register_unstructure_hook_factory(
            lambda t: t is alias, lambda _, active: partial(unstructure, active)
        )
