"""External planner loss and recomputation acceptance policy."""

from collections import defaultdict
from typing import Any

from ydt_core.experimental.distributed.pipeline_parallel.schedule_builders.validation_logic import (
    PolicyValidationResult,
)

LOSS_OPS = {"mtp_loss", "cross_entropy", "load_balancing_loss"}


def validate_planner_policy(  # noqa: PLR0912
    meta_document: dict[str, Any], schedule_document: dict[str, Any]
) -> PolicyValidationResult:
    """Retain the external planner's loss retention and recomputation rules."""
    stages = meta_document["stages"]
    rank_plans = schedule_document["rank_plans"]
    errors: list[str] = []
    for rank, plan in enumerate(rank_plans):
        for gid, group in (plan.get("fsdp") or {}).get("groups", {}).items():
            errors.extend(
                f"rank{rank}: группа {gid} без {kind}-буфера"
                for kind in ("data", "grad")
                if group[f"{kind}_buffer_id"] is None
            )
    if any(stage["stage_type"] == "GRAD_W" for stage in stages.values()) or any(
        task["task_type"] == "model" and task["type"] == "GRAD_W"
        for plan in rank_plans
        for task in plan["steps"]
    ):
        return {
            "ok": not errors,
            "errors": errors,
            "warnings": [],
            "n_errors": len(errors),
            "n_warnings": 0,
        }
    loss_tids = {
        tensor["id"]
        for tensor in meta_document["tensors"].values()
        if tensor.get("producer_stage")
        and not tensor.get("consumer_stages")
        and stages.get(tensor["producer_stage"], {}).get("op_name") in LOSS_OPS
    }
    for rank, plan in enumerate(rank_plans):
        for index, task in enumerate(plan["steps"]):
            if task["task_type"] == "drop_tensor":
                for tid, _mb in task["tensors_to_drop"]:
                    if tid in loss_tids:
                        errors.append(
                            f"rank{rank} #{index}: DROP лосса t{tid} — запрещено"
                        )
    fwd_runs: defaultdict[tuple[str, int], int] = defaultdict(int)
    for plan in rank_plans:
        for t in plan["steps"]:
            if t["task_type"] == "model" and t["type"] == "FORWARD":
                fwd_runs[(t["stage_id"], t["micro_batch_idx"])] += 1
    bad_loss = set()
    for (sid, _mb), n in fwd_runs.items():
        if n > 1:
            stage = stages.get(f"{sid}|FORWARD")
            if stage and stage.get("op_name") in LOSS_OPS:
                bad_loss.add(sid)
    for sid in sorted(bad_loss):
        errors.append(  # noqa: PERF401
            f"стейдж {sid} ({stages[f'{sid}|FORWARD']['op_name']}) рекомпьютится — лосс-стейдж "
            f"обязан исполняться раз на микробатч (двойной учёт лосса)"
        )

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": [],
        "n_errors": len(errors),
        "n_warnings": 0,
    }
