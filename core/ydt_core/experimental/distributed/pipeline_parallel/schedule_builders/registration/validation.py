"""External-builder acceptance policy layered on shared execution validation."""

from __future__ import annotations

import json
from typing import Any

from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders.validation import (
    ScheduleValidationError,
    ValidationIssue,
    ValidationReport,
    _validate_schedule,
)
from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders.validation import (
    load_metadata as _load_metadata,
)

from .validation_policy import validate_planner_policy

__all__ = [
    "ScheduleValidationError",
    "ValidationIssue",
    "ValidationReport",
    "load_metadata",
    "validate_schedule",
]


def _check_external_metadata(document: dict[str, Any]) -> None:
    for stage in document["stages"].values():
        stage_id = stage["stage_id"]
        if not stage_id.isdecimal() or str(int(stage_id)) != stage_id:
            raise ValueError(f"Unsupported non-canonical numeric stage ID {stage_id!r}")
        references = [
            ref
            for direction in ("inputs_meta_dict", "outputs_meta_dict")
            for refs in stage[direction].values()
            for ref in refs
        ]
        for field in ("args_meta", "kwargs_meta"):
            references.extend(stage[field]["leaves"])
        if any(ref.get("$ref") == "func" for ref in references):
            raise ValueError("unsupported function metadata reference")


def load_metadata(data: bytes) -> dict[str, Any]:
    document = _load_metadata(data)
    _check_external_metadata(document)
    return document


def validate_schedule(
    meta_document: dict[str, Any], schedule_document: dict[str, Any]
) -> ValidationReport:
    try:
        load_metadata(json.dumps(meta_document).encode())
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as error:
        return ValidationReport(
            errors=(ValidationIssue("metadata.invalid", str(error)),)
        )
    report = _validate_schedule(
        meta_document, schedule_document, require_reclamation=True
    )
    if report.errors:
        return report
    for rank, plan in enumerate(schedule_document["rank_plans"]):
        for step, task in enumerate(plan["steps"]):
            if task["task_type"] == "fsdp":
                expected = None if task["type"] == "REDUCE" else 0
                if any(microbatch != expected for _, microbatch in task["tensor_ids"]):
                    return ValidationReport(
                        errors=(
                            ValidationIssue(
                                "schedule.invalid",
                                f"rank {rank} step {step}: invalid FSDP tensor microbatch",
                            ),
                        ),
                        warnings=report.warnings,
                    )
    policy = validate_planner_policy(meta_document, schedule_document)
    return ValidationReport(
        errors=tuple(
            ValidationIssue("schedule.invalid", message) for message in policy["errors"]
        ),
        warnings=report.warnings,
    )
