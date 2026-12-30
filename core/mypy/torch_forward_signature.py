"""Mypy plugin for PyTorch module call signatures, implemented by TorchPlugin."""

import re
import tomllib
from collections.abc import Callable
from os.path import relpath
from pathlib import Path
from typing import TYPE_CHECKING, cast

from mypy.checkmember import analyze_member_access
from mypy.nodes import TypeInfo
from mypy.plugin import ClassDefContext, MethodSigContext, Plugin, ReportConfigContext
from mypy.server.trigger import make_trigger
from mypy.types import CallableType, FunctionLike, Instance, Overloaded, get_proper_type

if TYPE_CHECKING:
    from mypy.checker import TypeChecker
    from mypy.options import Options


def module_call_signature(ctx: MethodSigContext) -> FunctionLike:
    """Use the bound forward signature when mypy checks a PyTorch module call.

    Mypy supplies the receiver type and its usual call signature in ``ctx``.
    For an nn.Module using PyTorch's inherited __call__, resolve forward as
    an instance method: this removes self and substitutes generic type arguments.
    Return its callable signature, including overloads, so mypy can check the
    call arguments and infer the return type. Keep mypy's usual signature for
    other receivers, custom __call__ implementations, or non-callable forward
    attributes.
    """
    instance = get_proper_type(ctx.type)
    if not isinstance(instance, Instance) or not instance.type.has_base(
        "torch.nn.modules.module.Module"
    ):
        return ctx.default_signature
    owner = next(base for base in instance.type.mro if "__call__" in base.names)
    if owner.fullname != "torch.nn.modules.module.Module":
        return ctx.default_signature
    signature = get_proper_type(
        analyze_member_access(
            "forward",
            instance,
            ctx.context,
            is_lvalue=False,
            is_super=False,
            is_operator=False,
            original_type=instance,
            chk=cast("TypeChecker", ctx.api),
        )
    )
    if isinstance(signature, (CallableType, Overloaded)):
        return signature
    return ctx.default_signature


def track_forward_dependency(ctx: ClassDefContext) -> None:
    """Tell dmypy to recheck module calls when a forward definition changes.

    Mypy invokes this callback while analyzing a subclass of nn.Module.
    Register dependencies from each ancestor's forward to this class's __call__
    so the daemon also notices changes to inherited forward signatures.
    Without these dependencies, it tracks __call__ alone and can reuse stale
    call types after forward is edited.
    """
    for base in ctx.cls.info.mro:
        ctx.api.add_plugin_dependency(
            make_trigger(f"{base.fullname}.forward"),
            target=make_trigger(f"{ctx.cls.fullname}.__call__"),
        )


class TorchPlugin(Plugin):
    """Make nn.Module instance calls use the declared forward signature in mypy.

    PyTorch's Module.__call__ accepts arbitrary arguments and returns Any, so
    mypy normally loses the types declared on forward when checking module(x).
    For example::

        from torch import Tensor, nn

        class Block(nn.Module):
            def forward(self, x: Tensor, *, scale: float = 1.0) -> Tensor:
                return x * scale

        block = Block()
        result = block(Tensor(), scale=2.0)  # Inferred as Tensor, rather than Any.
        block("bad")  # Mypy reports an incompatible argument type.

    The plugin provides forward's signature for calls using PyTorch's inherited
    __call__ and tracks forward edits for incremental daemon checks. It preserves
    custom __call__ signatures and does not change runtime dispatch or hooks.
    Forward hooks are assumed to preserve the declared return type.

    Plugin can be configured in pyproject.toml:

    [tool.torch-forward-signature]
    callsite_path_filter = [ "...", "...", ... ] # optional list of regexps
    callsite_path_exclude = [ "...", "...", ... ] # optional list of regexps

    Options `callsite_path_filter` and `callsite_path_exclude` allow choosing subset
    of call sites (.py file paths) where __call__ is given correct signature:
    - If callsite_path_filter is specified, path must match any regexp from the list
    - If callsite_path_exclude is specified, no regexp should match the path
    path for matching is configuration-relative POSIX path.
    """

    def __init__(self, options: "Options") -> None:
        """Read and compile call-site filters from mypy's TOML configuration.

        Resolve paths relative to the configuration directory, regardless of
        mypy's working directory. Reject malformed filters during plugin loading.
        Non-TOML configurations retain the default unrestricted behavior.
        """
        super().__init__(options)
        self._config_root = (
            Path(options.config_file).resolve().parent
            if options.config_file is not None
            else Path.cwd()
        )
        self._path_filters: dict[str, list[str] | None] = {
            "callsite_path_filter": None,
            "callsite_path_exclude": None,
        }
        if options.config_file is not None and options.config_file.endswith(".toml"):
            with Path(options.config_file).open("rb") as config_file:
                config = tomllib.load(config_file)
            section = config.get("tool", {}).get("torch-forward-signature", {})
            for option in self._path_filters:
                if option not in section:
                    continue
                filters = section[option]
                if not isinstance(filters, list) or not all(
                    isinstance(pattern, str) for pattern in filters
                ):
                    raise ValueError(f"{option} must be a list of regex strings")
                self._path_filters[option] = filters
        callsite_path_filter = self._path_filters["callsite_path_filter"]
        self._callsite_patterns = (
            [re.compile(pattern) for pattern in callsite_path_filter]
            if callsite_path_filter is not None
            else None
        )
        self._exclude_patterns = [
            re.compile(pattern)
            for pattern in self._path_filters["callsite_path_exclude"] or []
        ]

    def report_config_data(
        self, ctx: ReportConfigContext
    ) -> dict[str, list[str] | None]:
        """Include filters in mypy's cache so changes cause modules to be rechecked."""
        return self._path_filters

    def _module_call_signature(self, ctx: MethodSigContext) -> FunctionLike:
        """Apply forward typing when the caller passes the filter and exclusions.

        Mypy supplies the caller's file path in ctx.api.path. Normalize it to a
        POSIX path relative to the configuration directory and use regex search
        semantics. Calls outside the filter or matching an exclusion keep
        mypy's original signature.
        """
        if self._callsite_patterns is not None or self._exclude_patterns:
            callsite_path = Path(
                relpath(Path(ctx.api.path).resolve(), self._config_root)
            ).as_posix()
            if self._callsite_patterns is not None and not any(
                pattern.search(callsite_path) for pattern in self._callsite_patterns
            ):
                return ctx.default_signature
            if any(pattern.search(callsite_path) for pattern in self._exclude_patterns):
                return ctx.default_signature
        return module_call_signature(ctx)

    def get_base_class_hook(
        self, fullname: str
    ) -> Callable[[ClassDefContext], None] | None:
        """Select dependency tracking when mypy analyzes a module subclass.

        Mypy passes the fully qualified name of a declared base class. Resolve
        that name and return track_forward_dependency if the base is nn.Module
        or one of its subclasses; otherwise leave class analysis unchanged.
        """
        symbol = self.lookup_fully_qualified(fullname)
        if (
            symbol is not None
            and isinstance(symbol.node, TypeInfo)
            and symbol.node.has_base("torch.nn.modules.module.Module")
        ):
            return track_forward_dependency
        return None

    def get_method_signature_hook(
        self, fullname: str
    ) -> Callable[[MethodSigContext], FunctionLike] | None:
        """Select the signature callback before mypy checks __call__ arguments.

        Mypy asks for a callback using the method's fully qualified name.
        Route __call__ methods through the call-site filter and receiver check
        to decide whether forward applies. Leave other methods alone.
        """
        if fullname.endswith(".__call__"):
            return self._module_call_signature
        return None


def plugin(version: str) -> type[Plugin]:
    """Return the plugin class for mypy's configuration-based plugin loader.

    Mypy calls this entry point with its version string and then instantiates
    the returned class. This plugin does not select behavior by version.
    """
    return TorchPlugin
