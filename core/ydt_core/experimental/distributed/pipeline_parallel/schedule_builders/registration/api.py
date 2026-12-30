"""Validated schedule construction without changing native builder dispatch."""

import logging
from pathlib import Path

from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders.schedule_base import (
    Schedule,
)
from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders.task_types import (
    schedule_from_dict,
    schedule_to_dict,
)

from .config import ScheduleConfig, validate_config
from .registry import lookup
from .validation import (
    ScheduleValidationError,
    ValidationIssue,
    ValidationReport,
    load_metadata,
    validate_schedule,
)


def build_schedule(meta_info_path: Path, config: ScheduleConfig) -> Schedule:
    """Build once, validate against immutable metadata, and return a canonical copy."""
    registration = lookup(config.type)
    validate_config(config)
    path = Path(meta_info_path)
    original = path.read_bytes()
    try:
        metadata = load_metadata(original)
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as error:
        raise ScheduleValidationError(
            ValidationReport(errors=(ValidationIssue("metadata.invalid", str(error)),))
        ) from error
    try:
        schedule = registration.entrypoint(path, config.config)
    except Exception as error:
        raise RuntimeError(
            f"Schedule builder {config.type!r} failed: {error}"
        ) from error
    try:
        current = path.read_bytes()
    except OSError as error:
        raise ValueError(
            "Metadata input became unreadable during schedule construction"
        ) from error
    if current != original:
        raise ValueError("Schedule builder modified the metadata input")
    if not isinstance(schedule, Schedule):
        raise TypeError(f"Schedule builder {config.type!r} must return Schedule")
    try:
        document = schedule_to_dict(schedule)
    except (TypeError, ValueError, KeyError, AttributeError) as error:
        raise ScheduleValidationError(
            ValidationReport(
                errors=(ValidationIssue("schedule.serialization", str(error)),)
            )
        ) from error
    report = validate_schedule(metadata, document)
    if not report.ok:
        raise ScheduleValidationError(report)
    for issue in report.warnings:
        logging.getLogger(__name__).warning("%s: %s", issue.code, issue.message)
    canonical = schedule_from_dict(document)
    canonical.builder_type = config.type
    return canonical
