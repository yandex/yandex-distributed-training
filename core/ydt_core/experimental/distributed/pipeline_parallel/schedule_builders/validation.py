"""Execution-correctness checks shared by all schedule acquisition paths."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders.schedule_base import (
    SCHEDULE_FORMAT_VERSION,
)
from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders.task_types import (
    schedule_from_dict,
    schedule_to_dict,
)

from .validation_fsdp import validate_fsdp
from .validation_logic import validate_execution_logic, validate_p2p


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str
    rank: int | None = None
    step: int | None = None
    stage_id: str | None = None
    tensor_id: int | None = None


@dataclass(frozen=True)
class ValidationReport:
    errors: tuple[ValidationIssue, ...] = ()
    warnings: tuple[ValidationIssue, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.errors


class ScheduleValidationError(ValueError):
    def __init__(self, report: ValidationReport):
        self.report = report
        super().__init__(
            "Invalid schedule: " + "; ".join(issue.message for issue in report.errors)
        )


_TENSOR_SOURCES = {
    "PARAM",
    "GRAD",
    "FWD_OUTPUT",
    "BWD_OUTPUT",
    "ACTIVATION",
    "GRAD_W_ACTIVATION",
}


def _validate_meta_reference(ref: Any, document: dict[str, Any], path: str) -> None:
    if (isinstance(ref, dict) and set(ref) == {"__pickle__"}) and (
        isinstance(ref["__pickle__"], str)
    ):
        return
    if not isinstance(ref, dict) or set(ref) != {"$ref", "id"}:
        raise ValueError(f"{path}: malformed metadata reference")
    kind, identifier = ref["$ref"], ref["id"]
    if kind == "func" and "func_metas" not in document:
        raise ValueError(
            f"{path}: unsupported function metadata reference without registry"
        )
    sections = {
        "tensor": "tensors",
        "cpu": "cpu_objects",
        "module": "modules",
        "func": "func_metas",
    }
    if not isinstance(kind, str) or kind not in sections:
        raise ValueError(f"{path}: unknown reference kind {kind!r}")
    valid_id = (
        type(identifier) is str
        if kind == "module"
        else type(identifier) is int and identifier >= 0
    )
    if not valid_id or str(identifier) not in document.get(sections[kind], {}):
        raise ValueError(f"{path}: invalid {kind} reference ID {identifier!r}")


def _validate_stage_consumers(
    item: dict[str, Any], document: dict[str, Any], path: str
) -> None:
    consumers = item.get("consumer_stages", [])
    if not isinstance(consumers, list) or any(
        not isinstance(stage, str) or stage not in document["stages"]
        for stage in consumers
    ):
        raise ValueError(f"{path}: unknown consumer stages")


def load_metadata(data: bytes) -> dict[str, Any]:  # noqa: PLR0912, PLR0915
    document = json.loads(data)
    if not isinstance(document, dict) or document.get("format_version") not in (
        "5",
        "6",
    ):
        raise ValueError(
            "Schedule validation requires metadata format version '5' or '6'"
        )
    for key in ("tensors", "stages", "modules", "cpu_objects", "storage_map"):
        if not isinstance(document.get(key), dict):
            raise ValueError(f"Metadata requires object section {key!r}")
    for key, module in document["modules"].items():
        if not isinstance(module, dict) or module.get("id") != key:
            raise ValueError(f"Invalid module metadata {key!r}")
        if not isinstance(module.get("param_meta_ids"), list):
            raise ValueError(f"Module {key} requires param_meta_ids")
        _validate_stage_consumers(module, document, f"modules.{key}")
        for tid in module["param_meta_ids"]:
            tensor = document["tensors"].get(str(tid))
            if (
                type(tid) is not int
                or not isinstance(tensor, dict)
                or tensor.get("source") != "PARAM"
            ):
                raise ValueError(f"Module {key} references invalid parameter {tid}")
    for key, tensor in document["tensors"].items():
        if not isinstance(tensor, dict) or str(tensor.get("id")) != key:
            raise ValueError(f"Invalid tensor metadata {key!r}")
        if type(tensor["id"]) is not int or tensor["id"] < 0:
            raise ValueError(f"Tensor {key} requires a nonnegative integer ID")
        if type(tensor.get("numel")) is not int or tensor["numel"] < 0:
            raise ValueError(f"Tensor {key} requires nonnegative numel")
        if tensor.get("source") not in _TENSOR_SOURCES:
            raise ValueError(f"Tensor {key} has unsupported source")
        producer = tensor.get("producer_stage")
        if producer is not None and (
            not isinstance(producer, str) or producer not in document["stages"]
        ):
            raise ValueError(f"Tensor {key} references unknown producer")
        _validate_stage_consumers(tensor, document, f"tensors.{key}")
        grad = tensor.get("grad_id")
        if grad is not None and (
            type(grad) is not int or str(grad) not in document["tensors"]
        ):
            raise ValueError(f"Tensor {key} references unknown gradient")
    for key, cpu in document["cpu_objects"].items():
        if (
            not isinstance(cpu, dict)
            or type(cpu.get("id")) is not int
            or cpu["id"] < 0
            or str(cpu["id"]) != key
        ):
            raise ValueError(f"Invalid CPU object metadata {key!r}")
        _validate_stage_consumers(cpu, document, f"cpu_objects.{key}")
    for key, tids in document["storage_map"].items():
        if not key.isdecimal() or str(int(key)) != key or not isinstance(tids, list):
            raise ValueError(f"Invalid storage metadata {key!r}")
        for tid in tids:
            if type(tid) is not int or str(tid) not in document["tensors"]:
                raise ValueError(f"Storage {key} references unknown tensor {tid!r}")
    for key, stage in document["stages"].items():
        if (
            not isinstance(stage, dict)
            or key != f"{stage.get('stage_id')}|{stage.get('stage_type')}"
        ):
            raise ValueError(f"Invalid stage metadata {key!r}")
        stage_id = stage["stage_id"]
        if type(stage_id) is not str or not stage_id:
            raise ValueError(f"Invalid stage ID {stage_id!r}")
        if stage["stage_type"] not in {"FORWARD", "BACKWARD", "GRAD_W"}:
            raise ValueError(
                f"Unsupported metadata stage variant {stage['stage_type']!r}"
            )
        if (
            type(stage.get("module_id")) is not str
            or stage["module_id"] not in document["modules"]
        ):
            raise ValueError(f"Stage {key} references unknown module")
        for direction in ("inputs", "outputs"):
            by_source = stage.get(f"{direction}_meta_dict")
            if not isinstance(by_source, dict):
                raise ValueError(f"Stage {key} requires {direction}_meta_dict")
            for source, refs in by_source.items():
                if source not in _TENSOR_SOURCES:
                    raise ValueError(f"Stage {key} has unsupported source {source!r}")
                if not isinstance(refs, list):
                    raise ValueError(
                        f"Stage {key} has malformed {direction} references"
                    )
                for index, ref in enumerate(refs):
                    _validate_meta_reference(
                        ref,
                        document,
                        f"stages.{key}.{direction}_meta_dict.{source}[{index}]",
                    )
                    if (ref.get("$ref") == "tensor") and (
                        document["tensors"][str(ref["id"])]["source"] != source
                    ):
                        raise ValueError(
                            f"Stage {key} tensor {ref['id']} source disagrees with {source}"
                        )
        for field in ("args_meta", "kwargs_meta"):
            collection = stage.get(field)
            if (
                not isinstance(collection, dict)
                or not isinstance(collection.get("leaves"), list)
                or not isinstance(collection.get("spec"), str)
            ):
                raise ValueError(f"Stage {key} requires a valid {field} collection")
            for index, ref in enumerate(collection["leaves"]):
                _validate_meta_reference(
                    ref, document, f"stages.{key}.{field}.leaves[{index}]"
                )
    return document


def validate_schedule(
    meta_document: dict[str, Any], schedule_document: dict[str, Any]
) -> ValidationReport:
    """Validate execution without requiring explicit end-of-schedule reclamation."""
    return _validate_schedule(
        meta_document, schedule_document, require_reclamation=False
    )


def _validate_schedule(  # noqa: PLR0912, PLR0915
    meta_document: dict[str, Any],
    schedule_document: dict[str, Any],
    *,
    require_reclamation: bool,
) -> ValidationReport:
    errors = []
    warnings = []
    try:
        load_metadata(json.dumps(meta_document).encode())
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as error:
        return ValidationReport(
            errors=(ValidationIssue("metadata.invalid", str(error)),)
        )
    try:
        if (
            not isinstance(schedule_document, dict)
            or type(schedule_document.get("format_version")) is not int
            or schedule_document.get("format_version")
            not in (2, 3, SCHEDULE_FORMAT_VERSION)
        ):
            raise ValueError(
                f"Schedules require format version 2, 3 or {SCHEDULE_FORMAT_VERSION}"
            )
        parsed = schedule_from_dict(schedule_document)
        schedule_document = schedule_to_dict(parsed)
        grad_w = any(
            stage["stage_type"] == "GRAD_W"
            for stage in meta_document["stages"].values()
        ) or any(
            task.get("task_type") == "model" and task.get("type") == "GRAD_W"
            for plan in schedule_document["rank_plans"]
            for task in plan["steps"]
        )
        for rank, plan in enumerate(schedule_document["rank_plans"]):
            for mid in plan["local_module_ids"]:
                if str(mid) not in meta_document["modules"]:
                    errors.append(f"rank {rank}: unknown module {mid}")  # noqa: PERF401
            group_params = parsed.rank_plans[rank].fsdp_group_param_ids() or {}
            parameter_groups = {
                tid: gid for gid, tids in group_params.items() for tid in tids
            }
            groups = (plan["fsdp"] or {}).get("groups", {})
            for gid, group in groups.items():
                if any(
                    mid not in plan["local_module_ids"] for mid in group["module_ids"]
                ):
                    errors.append(
                        f"rank {rank}: group {gid} references non-local modules"
                    )
                    continue
                allowed = {
                    tid
                    for mid in group["module_ids"]
                    for tid in meta_document["modules"][mid]["param_meta_ids"]
                }
                if not set(group_params[gid]) <= allowed:
                    errors.append(
                        f"rank {rank}: group {gid} contains parameters outside its modules"
                    )
            for gid, parameters in group_params.items():
                reductions = sum(
                    task["task_type"] == "fsdp"
                    and task["type"] == "REDUCE"
                    and task["fsdp_group_id"] == gid
                    for task in plan["steps"]
                )
                has_gradients = any(
                    meta_document["tensors"][str(tid)].get("grad_id") is not None
                    for tid in parameters
                )
                if not grad_w and has_gradients and reductions == 0:
                    errors.append(
                        f"rank {rank}: FSDP group {gid!r} requires REDUCE "
                        f"for accumulated gradients; found {reductions}"
                    )
            for index, task in enumerate(plan["steps"]):
                if task["task_type"] == "model":
                    kind = task["type"]
                    if kind not in {"FORWARD", "BACKWARD", "GRAD_W"}:
                        errors.append(
                            f"rank {rank} step {index}: unsupported model variant {kind}"
                        )
                    if task["micro_batch_idx"] >= schedule_document["n_microbatches"]:
                        errors.append(
                            f"rank {rank} step {index}: microbatch out of range"
                        )
                    key = f"{task['stage_id']}|{kind}"
                    stage = meta_document["stages"].get(key)
                    if stage is None:
                        errors.append(f"rank {rank} step {index}: unknown stage {key}")
                    elif stage["module_id"] not in plan["local_module_ids"]:
                        errors.append(
                            f"rank {rank} step {index}: stage module is not local"
                        )
                    elif plan["fsdp"] is not None:
                        required = {
                            ref["id"]
                            for ref in stage["inputs_meta_dict"].get("PARAM", [])
                            if ref.get("$ref") == "tensor"
                        }
                        if required - parameter_groups.keys():
                            errors.append(
                                f"rank {rank} step {index}: PARAM inputs missing from FSDP groups"
                            )
                if task["task_type"] == "p2p":
                    if task["type"] not in {"SEND", "RECV", "YCCL_SEND", "YCCL_RECV"}:
                        errors.append(
                            f"rank {rank} step {index}: unsupported P2P variant {task['type']}"
                        )
                    if (
                        task["local_rank"] != rank
                        or task["peer_rank"] == rank
                        or not 0 <= task["peer_rank"] < schedule_document["n_chunks"]
                    ):
                        errors.append(
                            f"rank {rank} step {index}: invalid local/peer rank"
                        )
                if task["task_type"] == "fsdp":
                    gid = task["fsdp_group_id"]
                    tids = {tid for tid, _ in task["tensor_ids"]}
                    expected_source = "GRAD" if task["type"] == "REDUCE" else "PARAM"
                    if any(
                        meta_document["tensors"].get(str(tid), {}).get("source")
                        != expected_source
                        for tid in tids
                    ):
                        errors.append(
                            f"rank {rank} step {index}: FSDP tensors must have source {expected_source}"
                        )
                    if task["type"] == "REDUCE":
                        expected_grads = {
                            meta_document["tensors"].get(str(tid), {}).get("grad_id")
                            for tid in group_params[gid]
                        } - {None}
                        if tids != expected_grads:
                            errors.append(
                                f"rank {rank} step {index}: REDUCE gradients do not match group parameters"
                            )
                if task["task_type"] == "drop_tensor":
                    for tid, _ in task["tensors_to_drop"]:
                        if meta_document["tensors"].get(str(tid), {}).get("source") in {
                            "PARAM",
                            "GRAD",
                        }:
                            errors.append(
                                f"rank {rank} step {index}: dropping non-freeable tensor {tid}"
                            )
                for field in (
                    "gpu_time",
                    "allocated_bytes",
                    "persistent_bytes",
                    "transient_bytes",
                ):
                    if field in task and not math.isfinite(task[field]):
                        errors.append(  # noqa: PERF401
                            f"rank {rank} step {index}: {field} must be finite"
                        )
                for field in (
                    "send_tensors",
                    "recv_tensors",
                    "tensors_to_drop",
                    "tensor_ids",
                ):
                    for tid, microbatch in task.get(field, []):
                        if str(tid) not in meta_document["tensors"]:
                            errors.append(
                                f"rank {rank} step {index}: unknown tensor {tid}"
                            )
                        if (
                            microbatch is not None
                            and not 0
                            <= microbatch
                            < schedule_document["n_microbatches"]
                        ):
                            errors.append(
                                f"rank {rank} step {index}: tensor microbatch out of range"
                            )
                        if task["task_type"] != "fsdp" and microbatch is None:
                            errors.append(
                                f"rank {rank} step {index}: dynamic tensor needs a microbatch"
                            )
        if not errors:
            if grad_w:
                errors.extend(validate_p2p(schedule_document)["errors"])
                warnings.append(
                    ValidationIssue(
                        "validation.grad_w_semantics_unchecked",
                        "GRAD_W is structurally accepted; tensor lifetimes, stage coverage/multiplicity, "
                        "gradient contribution/reduction completeness and FSDP execution lifecycles were not checked.",
                    )
                )
            else:
                logical = validate_execution_logic(meta_document, schedule_document)
                errors.extend(logical["errors"])
                if require_reclamation:
                    errors.extend(logical["reclamation_errors"])
            fsdp = validate_fsdp(meta_document, schedule_document)
            errors.extend(fsdp["errors"])
            warnings.extend(
                ValidationIssue("schedule.warning", message)
                for message in fsdp.get("warnings", [])
            )
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as error:
        errors.append(f"Malformed schedule: {error}")
    return ValidationReport(
        errors=tuple(
            ValidationIssue("schedule.invalid", message) for message in errors
        ),
        warnings=tuple(warnings),
    )
