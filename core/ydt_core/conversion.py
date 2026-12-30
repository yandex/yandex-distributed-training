"""Bidirectional checkpoint conversions with full names on both sides of each tree."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from enum import Enum, auto
from functools import partial
from typing import Self

import torch
from torch import Tensor, nn

from ydt_core.adapters import (
    ModuleWithCanonicalStateDictAdapter,
    ModuleWithHFStateDictAdapter,
    get_named_buffers,
    get_named_children,
    get_named_parameters,
)
from ydt_core.distributed.activation_checkpointing import unwrap_module
from ydt_core.hf_format import HFFormat

type State = dict[str, Tensor]
type TensorFn = Callable[[Tensor], Tensor]


# Implement the adapter protocols structurally. Protocol bases here break FSDP's
# dynamic class replacement when a mixin precedes nn.Module.
class CanonicalConversionMixin:
    def canonical_conversion(self, ctx: CanonicalConversionContext) -> Conversion:
        raise NotImplementedError

    def convert_state_dict_to_canonical(self, state_dict: State) -> State:
        return (
            self.canonical_conversion(CanonicalConversionContext()).forward(state_dict)
            if state_dict
            else {}
        )

    def convert_state_dict_from_canonical(self, state_dict: State) -> State:
        return (
            self.canonical_conversion(CanonicalConversionContext()).backward(state_dict)
            if state_dict
            else {}
        )

    @property
    def canonical_fqns(self) -> Iterable[str]:
        return self.canonical_conversion(CanonicalConversionContext()).target_keys()

    @property
    def canonical_fqn_to_shard_dim_mapping(self) -> dict[str, int]:
        return self.canonical_conversion(CanonicalConversionContext()).shard_dims()


class HFConversionMixin:
    def hf_conversion(self, ctx: HFConversionContext) -> Conversion:
        raise NotImplementedError

    def convert_state_dict_to_hf(
        self, state_dict: State, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> State:
        ctx = HFConversionContext(hf_format=hf_format)
        return self.hf_conversion(ctx).forward(state_dict) if state_dict else {}

    def convert_state_dict_from_hf(
        self, state_dict: State, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> State:
        ctx = HFConversionContext(hf_format=hf_format)
        return self.hf_conversion(ctx).backward(state_dict) if state_dict else {}

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> Iterable[str]:
        return self.hf_conversion(
            HFConversionContext(hf_format=hf_format)
        ).target_keys()

    def hf_fqn_to_shard_dim_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        return self.hf_conversion(HFConversionContext(hf_format=hf_format)).shard_dims()


class ConversionMixin(CanonicalConversionMixin, HFConversionMixin):
    pass


class Conversion(ABC):
    """Names are known at construction. Each call processes one independent slice."""

    @abstractmethod
    def source_keys(self) -> tuple[str, ...]: ...

    @abstractmethod
    def target_keys(self) -> tuple[str, ...]: ...

    @abstractmethod
    def forward(self, state: State) -> State: ...

    @abstractmethod
    def backward(self, state: State) -> State: ...

    def target_info(self, key: str) -> TargetInfo:
        return TargetInfo()

    def shard_dims(self) -> dict[str, int]:
        return {
            key: dim
            for key in self.target_keys()
            if (dim := self.target_info(key).shard_dim) is not None
        }


class Fusion(Enum):
    ROWS = auto()
    SAME = auto()


@dataclass(frozen=True)
class TargetInfo:
    shard_dim: int | None = 0
    fusion: Fusion = Fusion.ROWS


@dataclass(frozen=True)
class ConversionContext:
    source_prefix: str = ""
    target_prefix: str = ""
    weight_dim: int = 0

    def child_ctx(
        self, source: str = "", target: str = "", *, weight_dim: int | None = None
    ) -> Self:
        return replace(
            self,
            source_prefix=self.source(source),
            target_prefix=self.target(target),
            weight_dim=self.weight_dim if weight_dim is None else weight_dim,
        )

    def source(self, name: str) -> str:
        return _join(self.source_prefix, name)

    def target(self, name: str) -> str:
        return _join(self.target_prefix, name)

    def tensor(
        self,
        source_name: str,
        target_name: str | None = None,
        *,
        forward_fn: TensorFn | None = None,
        backward_fn: TensorFn | None = None,
        shard_dim: int | None = 0,
        fusion: Fusion = Fusion.ROWS,
    ) -> Leaf:
        return Leaf(
            self.source(source_name),
            self.target(source_name if target_name is None else target_name),
            forward_fn=forward_fn,
            backward_fn=backward_fn,
            shard_dim=shard_dim,
            fusion=fusion,
        )

    def module(
        self,
        module: object,
        source: str = "",
        target: str | None = None,
        *,
        weight_dim: int | None = None,
    ) -> Conversion:
        if module is None:
            return Combine()
        ctx = self.child_ctx(
            source, source if target is None else target, weight_dim=weight_dim
        )
        if isinstance(module, nn.Module):
            module = unwrap_module(module)
        return ctx._convert(module)

    def _convert(self, module: object) -> Conversion:
        raise NotImplementedError

    def _identity(self, module: object) -> Conversion:
        if not isinstance(module, nn.Module):
            raise TypeError(
                f"Expected a module or state dict adapter, got {type(module)}"
            )
        return Combine(
            *(self.module(child, name) for name, child in get_named_children(module)),
            *(
                self.tensor(name, shard_dim=self.weight_dim if t.ndim > 1 else 0)
                for name, t in get_named_parameters(module, recurse=False)
            ),
            *(
                self.tensor(name, shard_dim=None)
                for name, _ in get_named_buffers(module, recurse=False, persistent=True)
            ),
        )


class CanonicalConversionContext(ConversionContext):
    def _convert(self, module: object) -> Conversion:
        if isinstance(module, CanonicalConversionMixin):
            return module.canonical_conversion(self)
        if isinstance(module, ModuleWithCanonicalStateDictAdapter):
            assert isinstance(module, nn.Module)
            return Custom(
                sources=_runtime_keys(module),
                targets=tuple(module.canonical_fqns),
                forward_fn=module.convert_state_dict_to_canonical,
                backward_fn=module.convert_state_dict_from_canonical,
                ctx=self,
                dims=module.canonical_fqn_to_shard_dim_mapping,
            )
        return self._identity(module)


@dataclass(frozen=True)
class HFConversionContext(ConversionContext):
    hf_format: HFFormat = HFFormat.DEFAULT

    def _convert(self, module: object) -> Conversion:
        if isinstance(module, HFConversionMixin):
            return module.hf_conversion(self)
        if isinstance(module, ModuleWithHFStateDictAdapter):
            assert isinstance(module, nn.Module)
            return Custom(
                sources=tuple(module.canonical_fqns)
                if isinstance(module, ModuleWithCanonicalStateDictAdapter)
                else CanonicalConversionContext().module(module).target_keys(),
                targets=tuple(module.hf_fqns(hf_format=self.hf_format)),
                forward_fn=partial(
                    module.convert_state_dict_to_hf, hf_format=self.hf_format
                ),
                backward_fn=partial(
                    module.convert_state_dict_from_hf, hf_format=self.hf_format
                ),
                ctx=self,
                dims=module.hf_fqn_to_shard_dim_mapping(hf_format=self.hf_format),
            )
        conversion = self._identity(module)
        if isinstance(module, ModuleWithCanonicalStateDictAdapter):
            canonical = {self.source(name) for name in module.canonical_fqns}
            sources = set(conversion.source_keys())
            if canonical != sources:
                raise ValueError(
                    f"{type(module).__name__} requires an explicit HF conversion. "
                    f"Missing canonical keys: {sorted(canonical - sources)}, "
                    f"unexpected keys: {sorted(sources - canonical)}"
                )
        return conversion


class Leaf(Conversion):
    def __init__(
        self,
        source_name: str,
        target_name: str,
        *,
        forward_fn: TensorFn | None = None,
        backward_fn: TensorFn | None = None,
        shard_dim: int | None = 0,
        fusion: Fusion = Fusion.ROWS,
    ) -> None:
        self.source_name = source_name
        self.target_name = target_name
        self.forward_fn = forward_fn
        self.backward_fn = backward_fn
        self.shard_dim = shard_dim
        self.fusion = fusion

    def source_keys(self) -> tuple[str, ...]:
        return (self.source_name,)

    def target_keys(self) -> tuple[str, ...]:
        return (self.target_name,)

    def target_info(self, key: str) -> TargetInfo:
        return TargetInfo(self.shard_dim, self.fusion)

    def forward(self, state: State) -> State:
        if self.source_name not in state:
            return {}
        t = state[self.source_name]
        return {self.target_name: self.forward_fn(t) if self.forward_fn else t}

    def backward(self, state: State) -> State:
        if self.target_name not in state:
            return {}
        t = state[self.target_name]
        return {self.source_name: self.backward_fn(t) if self.backward_fn else t}


class Combine(Conversion):
    """Independent children may share prefixes, but never a complete key."""

    def __init__(self, *children: Conversion):
        self.children = children
        self.sources = _unique(k for child in children for k in child.source_keys())
        self.owners: dict[str, Conversion] = {}
        for child in children:
            for key in child.target_keys():
                if key in self.owners:
                    raise ValueError(f"Duplicate conversion key: {key}")
                self.owners[key] = child
        self.targets = tuple(self.owners)

    def source_keys(self) -> tuple[str, ...]:
        return self.sources

    def target_keys(self) -> tuple[str, ...]:
        return self.targets

    def target_info(self, key: str) -> TargetInfo:
        return self.owners[key].target_info(key)

    def forward(self, state: State) -> State:
        result: State = {}
        for child in self.children:
            local = _select(state, child.source_keys())
            if local:
                result.update(child.forward(local))
        return result

    def backward(self, state: State) -> State:
        result: State = {}
        for child in self.children:
            local = _select(state, child.target_keys())
            if local:
                result.update(child.backward(local))
        return result


class Fuse(Conversion):
    """Join matching fields. Omit sizes for equally sized projections."""

    def __init__(
        self,
        *children: Conversion,
        sizes: tuple[int, ...] | None = None,
        heads: int | None = None,
        dim: int = 0,
    ):
        if not children:
            raise ValueError("Fuse requires at least one child")
        if sizes is not None and (
            len(sizes) != len(children) or any(n <= 0 for n in sizes)
        ):
            raise ValueError("Expected one positive size per projection")
        if heads is not None and (
            dim or heads <= 0 or any(n % heads for n in sizes or ())
        ):
            raise ValueError("Invalid head grouping")
        self.children = children
        self.sizes = sizes
        self.heads = heads
        self.dim = dim
        self.sources = _unique(k for child in children for k in child.source_keys())
        self.targets = children[0].target_keys()
        for child in children[1:]:
            if set(child.target_keys()) != set(self.targets):
                raise ValueError("Incompatible fields in fused projections")
            for key in self.targets:
                if child.target_info(key) != self.target_info(key):
                    raise ValueError(f"Incompatible fusion rules for {key}")

    def source_keys(self) -> tuple[str, ...]:
        return self.sources

    def target_keys(self) -> tuple[str, ...]:
        return self.targets

    def target_info(self, key: str) -> TargetInfo:
        return self.children[0].target_info(key)

    def forward(self, state: State) -> State:
        parts = [
            child.forward(_select(state, child.source_keys()))
            for child in self.children
        ]
        if any(part.keys() != parts[0].keys() for part in parts[1:]):
            raise ValueError(
                f"Incomplete fused projection: {[list(part) for part in parts]}"
            )
        result: State = {}
        for key in parts[0]:
            values = [part[key] for part in parts]
            if self.target_info(key).fusion == Fusion.SAME:
                result[key] = require_equal(values)
            else:
                result[key] = _join_rows(values, self.sizes, self.heads, self.dim)
        return result

    def backward(self, state: State) -> State:
        parts: list[State] = [{} for _ in self.children]
        for key, tensor in _select(state, self.targets).items():
            if self.target_info(key).fusion == Fusion.SAME:
                values = (tensor,) * len(parts)
            else:
                sizes = self.sizes or (tensor.size(self.dim) // len(parts),) * len(
                    parts
                )
                values = _split_rows(tensor, sizes, self.heads, self.dim)
            for part, value in zip(parts, values, strict=True):
                part[key] = value
        result: State = {}
        for child, local in zip(self.children, parts, strict=True):
            result.update(child.backward(local))
        return result


class Duplicate(Conversion):
    """Expose several aliases for each child output. One consistent copy suffices."""

    def __init__(self, child: Conversion, *, targets: Callable[[str], tuple[str, ...]]):
        self.child = child
        self.names = {k: targets(k) for k in child.target_keys()}
        if any(not names for names in self.names.values()):
            raise ValueError("Duplicate requires at least one target per key")
        self.targets = _unique(
            alias for names in self.names.values() for alias in names
        )
        self.owners = {alias: k for k, names in self.names.items() for alias in names}

    def source_keys(self) -> tuple[str, ...]:
        return self.child.source_keys()

    def target_keys(self) -> tuple[str, ...]:
        return self.targets

    def target_info(self, key: str) -> TargetInfo:
        return self.child.target_info(self.owners[key])

    def forward(self, state: State) -> State:
        return {
            alias: t
            for k, t in self.child.forward(state).items()
            for alias in self.names[k]
        }

    def backward(self, state: State) -> State:
        local = {}
        for key, names in self.names.items():
            if copies := _select(state, names):
                local[key] = require_equal(list(copies.values()))
        return self.child.backward(local)


class Split(Conversion):
    """Unbind a bank, or split it into chunks of the specified sizes."""

    def __init__(
        self,
        child: Conversion,
        *,
        targets: Callable[[str], tuple[str, ...]],
        dim: int = 0,
        sizes: tuple[int, ...] | None = None,
    ):
        self.child = child
        self.dim = dim
        self.sizes = sizes
        self.names = {key: targets(key) for key in child.target_keys()}
        self.info: dict[str, TargetInfo] = {}
        for key, names in self.names.items():
            if not names or (sizes is not None and len(sizes) != len(names)):
                raise ValueError(f"Invalid split targets for {key}")
            info = child.target_info(key)
            axis = info.shard_dim
            if sizes is None and axis is not None and axis >= dim:
                info = replace(info, shard_dim=None if axis == dim else axis - 1)
            for name in names:
                if name in self.info:
                    raise ValueError(f"Duplicate conversion key: {name}")
                self.info[name] = info

    def source_keys(self) -> tuple[str, ...]:
        return self.child.source_keys()

    def target_keys(self) -> tuple[str, ...]:
        return tuple(self.info)

    def target_info(self, key: str) -> TargetInfo:
        return self.info[key]

    def forward(self, state: State) -> State:
        result: State = {}
        for key, tensor in self.child.forward(state).items():
            names = self.names[key]
            if self.sizes is None:
                if tensor.ndim <= self.dim or tensor.size(self.dim) != len(names):
                    raise ValueError(f"Expected {len(names)} groups for {names[0]}")
                parts = tensor.unbind(self.dim)
            else:
                parts = _split_rows(tensor, self.sizes, None, self.dim)
            result.update(zip(names, parts, strict=True))
        return result

    def backward(self, state: State) -> State:
        local = {}
        for key, names in self.names.items():
            parts = list(_select(state, names).values())
            if not parts:
                continue
            if len(parts) != len(names):
                raise ValueError(f"Incomplete split field: {names}")
            if self.sizes is None:
                if any(t.dtype != parts[0].dtype for t in parts[1:]):
                    raise ValueError(f"Inconsistent dtype for {key}")
                local[key] = torch.stack(parts, dim=self.dim)
            else:
                local[key] = _join_rows(parts, self.sizes, None, self.dim)
        return self.child.backward(local)


@dataclass
class Custom(Conversion):
    """Adapt an existing pair of local state converters to the enclosing FQNs."""

    sources: tuple[str, ...]
    targets: tuple[str, ...]
    forward_fn: Callable[[State], State]
    backward_fn: Callable[[State], State]
    ctx: ConversionContext
    dims: dict[str, int] | None = None

    def source_keys(self) -> tuple[str, ...]:
        return tuple(self.ctx.source(k) for k in self.sources)

    def target_keys(self) -> tuple[str, ...]:
        return tuple(self.ctx.target(k) for k in self.targets)

    def target_info(self, key: str) -> TargetInfo:
        if self.dims is None:
            return TargetInfo()
        return TargetInfo(
            shard_dim=self.dims.get(key.removeprefix(self.ctx.target_prefix + "."))
        )

    def forward(self, state: State) -> State:
        local = {
            k: state[self.ctx.source(k)]
            for k in self.sources
            if self.ctx.source(k) in state
        }
        return (
            {self.ctx.target(k): v for k, v in self.forward_fn(local).items()}
            if local
            else {}
        )

    def backward(self, state: State) -> State:
        local = {
            k: state[self.ctx.target(k)]
            for k in self.targets
            if self.ctx.target(k) in state
        }
        return (
            {self.ctx.source(k): v for k, v in self.backward_fn(local).items()}
            if local
            else {}
        )


def require_equal(values: list[Tensor]) -> Tensor:
    first = values[0]
    for t in values[1:]:
        if (
            t.shape != first.shape
            or t.dtype != first.dtype
            or (not t.is_meta and not torch.equal(t, first))
        ):
            raise ValueError("Shared fields require matching values")
    return first


def _join_rows(
    values: list[Tensor], sizes: tuple[int, ...] | None, heads: int | None, dim: int
) -> Tensor:
    actual = tuple(t.size(dim) for t in values)
    expected = sizes or (actual[0],) * len(values)
    if actual != expected:
        raise ValueError(
            f"Expected projection sizes {expected} on dim {dim}, got {actual}"
        )
    if any(t.dtype != values[0].dtype for t in values[1:]):
        raise ValueError("Cannot combine checkpoint tensors with different dtypes")
    if heads is None:
        return torch.cat(values, dim)
    if dim or any(t.shape[0] % heads for t in values):
        raise ValueError("Head groups must divide each projection's rows")
    per_head = [torch.unflatten(t, 0, (heads, -1)) for t in values]
    return torch.cat(per_head, dim=1).flatten(0, 1)


def _split_rows(
    t: Tensor, sizes: tuple[int, ...], heads: int | None, dim: int
) -> tuple[Tensor, ...]:
    if heads is None:
        return torch.split(t, list(sizes), dim)
    parts = torch.split(
        torch.unflatten(t, 0, (heads, -1)), [size // heads for size in sizes], 1
    )
    return tuple(part.flatten(0, 1) for part in parts)


def _runtime_keys(module: nn.Module) -> tuple[str, ...]:
    return (
        *(name for name, _ in get_named_parameters(module)),
        *(name for name, _ in get_named_buffers(module, persistent=True)),
    )


def _select(state: State, keys: tuple[str, ...]) -> State:
    return {k: state[k] for k in keys if k in state}


def _unique(keys: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    result = tuple(keys)
    for k in result:
        if k in seen:
            raise ValueError(f"Duplicate conversion key: {k}")
        seen.add(k)
    return result


def _join(prefix: str, suffix: str) -> str:
    return f"{prefix}.{suffix}" if prefix and suffix else prefix or suffix
