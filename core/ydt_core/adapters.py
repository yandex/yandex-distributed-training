from collections.abc import Generator, Iterable
from typing import TYPE_CHECKING, Any, Self

import torch
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    _CHECKPOINT_WRAPPED_MODULE,
    ActivationWrapper,
)
from torch.distributed.checkpoint.state_dict import (  # type: ignore[attr-defined]
    OptimizerStateType,
    StateDictOptions,
    ValueType,
    _IncompatibleKeys,
)
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict as dcp_get_model_state_dict,
)
from torch.distributed.checkpoint.state_dict import (
    get_optimizer_state_dict as dcp_get_optimizer_state_dict,
)
from torch.distributed.checkpoint.state_dict import (
    set_model_state_dict as dcp_set_model_state_dict,
)
from torch.distributed.checkpoint.state_dict import (
    set_optimizer_state_dict as dcp_set_optimizer_state_dict,
)
from torch.distributed.checkpoint.stateful import Stateful
from typing_extensions import Protocol, runtime_checkable  # noqa: UP035

from ydt_core.distributed.activation_checkpointing import unwrap_module
from ydt_core.hf_format import HFFormat

if TYPE_CHECKING:
    from ydt_core.nn.modules import ModuleConfigBase


def get_model_state_dict(
    model: Stateful,
    *,
    options: StateDictOptions | None = None,
) -> dict[str, ValueType]:
    assert isinstance(model, nn.Module)
    return dcp_get_model_state_dict(model, options=options)


def get_optimizer_state_dict(
    model: Stateful,
    optimizers: torch.optim.Optimizer | Iterable[torch.optim.Optimizer],
    *,
    options: StateDictOptions | None = None,
) -> OptimizerStateType:
    assert isinstance(model, nn.Module)
    return dcp_get_optimizer_state_dict(model, optimizers, options=options)


def set_model_state_dict(
    model: Stateful,
    model_state_dict: dict[str, ValueType],
    *,
    options: StateDictOptions | None = None,
) -> _IncompatibleKeys:
    assert isinstance(model, nn.Module)
    return dcp_set_model_state_dict(model, model_state_dict, options=options)


def set_optimizer_state_dict(
    model: Stateful,
    optimizers: torch.optim.Optimizer | Iterable[torch.optim.Optimizer],
    optim_state_dict: OptimizerStateType,
    *,
    options: StateDictOptions | None = None,
) -> None:
    assert isinstance(model, nn.Module)
    return dcp_set_optimizer_state_dict(
        model, optimizers, optim_state_dict, options=options
    )


def get_named_modules(
    module: nn.Module, *, remove_duplicate: bool = True
) -> Generator[tuple[str, nn.Module]]:
    return (
        (
            ".".join(
                filter(lambda x: x != _CHECKPOINT_WRAPPED_MODULE, name.split("."))
            ),
            module,
        )
        for name, module in module.named_modules(remove_duplicate=remove_duplicate)
        if not isinstance(module, ActivationWrapper)
    )


def get_named_children(module: nn.Module) -> Generator[tuple[str, nn.Module]]:
    return ((name, unwrap_module(module)) for name, module in module.named_children())


def get_named_parameters(
    module: nn.Module, recurse: bool = True
) -> Generator[tuple[str, nn.Parameter]]:
    return (
        (f"{f'{module_fqn}.' if module_fqn else ''}{name}", param)
        for module_fqn, module in (
            get_named_modules(module) if recurse else (("", module),)
        )
        for name, param in module.named_parameters(recurse=False)
    )


def get_named_buffers(
    module: nn.Module, recurse: bool = True, persistent: bool | None = None
) -> Generator[tuple[str, torch.Tensor]]:
    return (
        (f"{f'{module_fqn}.' if module_fqn else ''}{name}", buffer)
        for module_fqn, module in (
            get_named_modules(module) if recurse else (("", module),)
        )
        for name, buffer in module.named_buffers(recurse=False)
        if (
            persistent is None
            or persistent != (name in module._non_persistent_buffers_set)
        )
    )


class ModelWithModuleFqnToIndexMapping(Stateful, Protocol):
    config: "ModuleConfigBase[Self]"

    @property
    def module_fqn_to_index_mapping(self) -> dict[str, int]: ...

    @property
    def fqn_to_index_mapping(self) -> dict[str, int]:
        assert isinstance(self, nn.Module)
        module_fqn_to_module = dict(get_named_modules(self))
        fqn_to_index: dict[str, int] = {}
        for module_fqn, index in self.module_fqn_to_index_mapping.items():
            module = module_fqn_to_module[module_fqn]
            for param_name, _ in get_named_parameters(module, recurse=False):
                fqn_to_index[f"{module_fqn}.{param_name}"] = index
            for buffer_name, _ in get_named_buffers(
                module, recurse=False, persistent=True
            ):
                fqn_to_index[f"{module_fqn}.{buffer_name}"] = index
        return fqn_to_index

    @property
    def index_to_fqns_mapping(self) -> dict[int, list[str]]:
        fqn_to_index = self.fqn_to_index_mapping
        index_to_fqns: dict[int, list[str]] = {}
        for fqn, index in fqn_to_index.items():
            index_to_fqns.setdefault(index, []).append(fqn)
        return index_to_fqns


@runtime_checkable
class ModuleWithHFStateDictAdapter(Protocol):
    def convert_state_dict_from_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]: ...

    def convert_state_dict_to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        hf_format: HFFormat = HFFormat.DEFAULT,
    ) -> dict[str, Any]: ...

    def hf_fqns(self, *, hf_format: HFFormat = HFFormat.DEFAULT) -> Iterable[str]: ...

    def hf_fqn_to_shard_dim_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]:
        return dict.fromkeys(self.hf_fqns(hf_format=hf_format), 0)


@runtime_checkable
class ModelWithHFStateDictAdapter(ModuleWithHFStateDictAdapter, Stateful, Protocol):
    def build_hf_config_dict(
        self,
        *,
        dtype: str | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
    ) -> dict[str, Any]: ...

    def hf_fqn_to_index_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[str, int]: ...

    def hf_index_to_fqns_mapping(
        self, *, hf_format: HFFormat = HFFormat.DEFAULT
    ) -> dict[int, list[str]]:
        fqn_to_index = self.hf_fqn_to_index_mapping(hf_format=hf_format)
        index_to_fqns: dict[int, list[str]] = {}
        for fqn, index in fqn_to_index.items():
            index_to_fqns.setdefault(index, []).append(fqn)
        return index_to_fqns


@runtime_checkable
class ModuleWithCanonicalStateDictAdapter(Protocol):
    def convert_state_dict_from_canonical(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, Any]:
        assert isinstance(self, nn.Module)
        result = dict(state_dict)
        for child_name, child in get_named_canonical_children(self):
            prefix = f"{child_name}."
            converted = child.convert_state_dict_from_canonical(
                {
                    key.removeprefix(prefix): value
                    for key, value in state_dict.items()
                    if key.startswith(prefix)
                }
            )
            for key in child.canonical_fqns:
                if key not in converted:
                    result.pop(f"{prefix}{key}", None)
            result.update({f"{prefix}{key}": value for key, value in converted.items()})
        return result

    def convert_state_dict_to_canonical(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, Any]:
        assert isinstance(self, nn.Module)
        result = dict(state_dict)
        for child_name, child in get_named_canonical_children(self):
            assert isinstance(child, nn.Module)
            prefix = f"{child_name}."
            converted = child.convert_state_dict_to_canonical(
                {
                    key.removeprefix(prefix): value
                    for key, value in state_dict.items()
                    if key.startswith(prefix)
                }
            )
            runtime_fqns = (
                *(key for key, _ in get_named_parameters(child)),
                *(key for key, _ in get_named_buffers(child, persistent=True)),
            )
            for key in runtime_fqns:
                if key not in converted:
                    result.pop(f"{prefix}{key}", None)
            result.update({f"{prefix}{key}": value for key, value in converted.items()})
        return result

    @property
    def canonical_fqns(self) -> Iterable[str]:
        assert isinstance(self, nn.Module)
        return list(_canonical_fqns(self))

    @property
    def canonical_fqn_to_shard_dim_mapping(self) -> dict[str, int]:
        assert isinstance(self, nn.Module)
        return dict(_canonical_shard_dims(self))


def _canonical_fqns(module: nn.Module) -> Iterable[str]:
    yield from (name for name, _ in get_named_parameters(module, recurse=False))
    yield from (
        name for name, _ in get_named_buffers(module, recurse=False, persistent=True)
    )
    for child_name, child in get_named_children(module):
        names = (
            child.canonical_fqns
            if isinstance(child, ModuleWithCanonicalStateDictAdapter)
            else _canonical_fqns(child)
        )
        yield from (f"{child_name}.{name}" for name in names)


def _canonical_shard_dims(module: nn.Module) -> Iterable[tuple[str, int]]:
    yield from ((name, 0) for name, _ in get_named_parameters(module, recurse=False))
    for child_name, child in get_named_children(module):
        dims = (
            child.canonical_fqn_to_shard_dim_mapping.items()
            if isinstance(child, ModuleWithCanonicalStateDictAdapter)
            else _canonical_shard_dims(child)
        )
        yield from ((f"{child_name}.{name}", dim) for name, dim in dims)


def get_named_canonical_children(
    module: nn.Module,
) -> Generator[tuple[str, ModuleWithCanonicalStateDictAdapter]]:
    for name, child in get_named_children(module):
        if isinstance(child, ModuleWithCanonicalStateDictAdapter):
            yield name, child
        else:
            for child_name, adapter in get_named_canonical_children(child):
                yield f"{name}.{child_name}", adapter


@runtime_checkable
class ModelWithCanonicalStateDictAdapter(
    ModuleWithCanonicalStateDictAdapter,
    ModelWithModuleFqnToIndexMapping,
    Stateful,
    Protocol,
):
    @property
    def canonical_fqn_to_index_mapping(self) -> dict[str, int]: ...

    @property
    def canonical_index_to_fqns_mapping(self) -> dict[int, list[str]]:
        index_to_fqns: dict[int, list[str]] = {}
        for fqn, index in self.canonical_fqn_to_index_mapping.items():
            index_to_fqns.setdefault(index, []).append(fqn)
        return index_to_fqns
