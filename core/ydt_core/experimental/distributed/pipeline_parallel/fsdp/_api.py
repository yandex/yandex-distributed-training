from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import torch
from torch.distributed.device_mesh import DeviceMesh


@dataclass(frozen=True, slots=True)
class FSDPGradientInput:
    parameter_id: int
    gradient: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class FSDPBindingTransition:
    parameters_changed: bool
    gradients_rebound: bool = False


class PPFSDPOpProvider(Protocol):
    mesh: DeviceMesh
    param_group: Any
    parameter_ids: tuple[int, ...]
    physical_resources: tuple[str, ...]
    stream_compute: torch.cuda.Stream

    def all_gather(self) -> FSDPBindingTransition: ...

    def reshard(self) -> FSDPBindingTransition: ...

    def prepare_reduce(self) -> None: ...

    def validate_accumulated_gradients(
        self, gradients: tuple[FSDPGradientInput, ...]
    ) -> None: ...

    def assign_accumulated_gradients(
        self,
        gradients: tuple[FSDPGradientInput, ...],
        *,
        stream: torch.cuda.Stream,
    ) -> None: ...

    def reduce_scatter(self) -> FSDPBindingTransition: ...

    def finalize_backward(self) -> None: ...

    def reset_sharded_params(self) -> None: ...


def snapshot_module_parameters(param_group: Any) -> tuple[torch.Tensor, ...]:
    parameters = []
    for fsdp_param in param_group.fsdp_params:
        module_info = fsdp_param._module_info
        parameter = getattr(module_info.module, module_info.param_name)
        if not isinstance(parameter, torch.Tensor):
            raise TypeError(
                f"FSDP parameter slot {module_info.param_name!r} contains "
                f"{type(parameter).__name__}, expected Tensor"
            )
        parameters.append(parameter)
    return tuple(parameters)


def binding_transition(
    before: tuple[torch.Tensor, ...], after: tuple[torch.Tensor, ...]
) -> FSDPBindingTransition:
    if len(before) != len(after):
        raise RuntimeError(
            "FSDP provider changed the number of module-visible parameter slots"
        )
    return FSDPBindingTransition(
        parameters_changed=any(
            old_parameter is not new_parameter
            for old_parameter, new_parameter in zip(before, after, strict=True)
        )
    )


def validate_gradient_ids(
    gradients: tuple[FSDPGradientInput, ...], parameter_ids: tuple[int, ...]
) -> dict[int, torch.Tensor | None]:
    if len(gradients) != len(parameter_ids):
        raise ValueError(
            f"Expected {len(parameter_ids)} FSDP gradients, got {len(gradients)}"
        )
    gradients_by_id: dict[int, torch.Tensor | None] = {}
    for gradient_input in gradients:
        if gradient_input.parameter_id in gradients_by_id:
            raise ValueError(
                f"Duplicate FSDP gradient parameter ID {gradient_input.parameter_id}"
            )
        gradients_by_id[gradient_input.parameter_id] = gradient_input.gradient
    if set(gradients_by_id) != set(parameter_ids):
        missing = sorted(set(parameter_ids) - set(gradients_by_id))
        unknown = sorted(set(gradients_by_id) - set(parameter_ids))
        raise ValueError(
            f"FSDP gradient ID mismatch: missing={missing}, unknown={unknown}"
        )
    return gradients_by_id


def module_parameters(params: Sequence[torch.Tensor]) -> list[torch.nn.Parameter]:
    parameters = []
    for parameter in params:
        if not isinstance(parameter, torch.nn.Parameter):
            raise TypeError("FSDP providers require module parameters")
        parameters.append(parameter)
    return parameters
