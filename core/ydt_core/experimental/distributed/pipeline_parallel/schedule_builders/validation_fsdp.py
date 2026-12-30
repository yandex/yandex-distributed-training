"""FSDP/export checks extracted from the production planner."""

from collections import defaultdict
from typing import Any

from .schedule_base import SCHEDULE_FORMAT_VERSION
from .validation_logic import PolicyValidationResult


class _Stage:
    def __init__(self, raw: dict[str, Any]) -> None:
        self.raw = raw
        self.stage_id = raw["stage_id"]
        self.type = raw["stage_type"]

    def tensor_refs(self, which: str) -> dict[str, list[int]]:
        return {
            source: [
                ref["id"]
                for ref in refs
                if isinstance(ref, dict) and ref.get("$ref") == "tensor"
            ]
            for source, refs in self.raw.get(f"{which}_meta_dict", {}).items()
        }


class _Meta:
    def __init__(self, raw: dict[str, Any]) -> None:
        self.stages = {key: _Stage(value) for key, value in raw["stages"].items()}


def validate_fsdp(  # noqa: PLR0912, PLR0915
    meta_document: dict[str, Any], exp: dict[str, Any]
) -> PolicyValidationResult:
    """Check FSDP structure, parameter availability, and data-buffer ownership."""
    meta = _Meta(meta_document)
    errors: list[str] = []
    warnings: list[str] = []
    pp_degree = exp["n_chunks"]
    rank_plans = exp["rank_plans"]
    inputs_of: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
    for stage in meta.stages.values():
        for ids in stage.tensor_refs("inputs").values():
            inputs_of[(stage.stage_id, stage.type)].extend(ids)

    if exp.get("format_version") not in (2, 3, SCHEDULE_FORMAT_VERSION):
        errors.append(
            f"format_version: ожидалось 2, 3 или {SCHEDULE_FORMAT_VERSION}, "
            f"получено {exp.get('format_version')!r}"
        )
    if len(rank_plans) != pp_degree:
        errors.append(f"rank_plans: {len(rank_plans)} рангов ≠ n_chunks {pp_degree}")
    for r, plan in enumerate(rank_plans):
        fsdp = plan["fsdp"]
        if fsdp is None:
            if any(t["task_type"] == "fsdp" for t in plan["steps"]):
                errors.append(f"rank{r}: FSDP-задачи без FSDP-плана")
            continue
        gids = set(fsdp["groups"])
        dmap = {gid: group["data_buffer_id"] for gid, group in fsdp["groups"].items()}
        gmap = {gid: group["grad_buffer_id"] for gid, group in fsdp["groups"].items()}
        dsz = fsdp["data_buffer_sizes"]
        gsz = fsdp["grad_buffer_sizes"]
        for gid in gids:
            if dmap[gid] is not None and dmap[gid] not in dsz:
                errors.append(f"rank{r}: буфер {dmap[gid]} без размера")
            if gmap[gid] is not None and gmap[gid] not in gsz:
                errors.append(f"rank{r}: grad-буфер {gmap[gid]} без размера")
        unused_data = set(dsz) - set(dmap.values())
        unused_grad = set(gsz) - set(gmap.values())
        if unused_data or unused_grad:
            errors.append(
                f"rank{r}: неиспользуемые FSDP-буферы: "
                f"data={sorted(unused_data)}, grad={sorted(unused_grad)}"
            )
        if any(size <= 0 for size in dsz.values()) or any(
            size <= 0 for size in gsz.values()
        ):
            errors.append(f"rank{r}: размеры FSDP-буферов должны быть положительными")
        unshard_ids: dict[str, list[int]] = {}
        for i, task in enumerate(plan["steps"]):
            if task["task_type"] != "fsdp":
                continue
            gid = task["fsdp_group_id"]
            if gid not in gids:
                errors.append(f"rank{r} #{i}: задача с неизвестной FSDP-группой {gid}")  # noqa: RUF001
                continue
            if task["type"] == "UNSHARD":
                ids = [tid for tid, _ in task["tensor_ids"]]
                if gid in unshard_ids and unshard_ids[gid] != ids:
                    errors.append(
                        f"rank{r}: несовпадающие UNSHARD tensor_ids группы {gid}"
                    )
                unshard_ids[gid] = ids
            elif task["type"] == "RESHARD" and [
                tid for tid, _ in task["tensor_ids"]
            ] != unshard_ids.get(gid):
                errors.append(
                    f"rank{r} #{i}: RESHARD tensor_ids группы {gid} "
                    "не совпадают с UNSHARD"  # noqa: RUF001
                )
        for gid in gids - unshard_ids.keys():
            errors.append(f"rank{r}: группа {gid} без UNSHARD")  # noqa: PERF401

    has_grad_w = any(stage.type == "GRAD_W" for stage in meta.stages.values()) or any(
        task["task_type"] == "model" and task["type"] == "GRAD_W"
        for plan in rank_plans
        for task in plan["steps"]
    )
    if not has_grad_w:
        for r, plan in enumerate(rank_plans):
            groups = (plan.get("fsdp") or {}).get("groups", {})
            parameter_groups = {
                tid: task["fsdp_group_id"]
                for task in plan["steps"]
                if task["task_type"] == "fsdp" and task["type"] == "UNSHARD"
                for tid, _ in task["tensor_ids"]
            }
            gbuf = {gid: group["data_buffer_id"] for gid, group in groups.items()}
            unsharded: set[str] = set()
            occupant: dict[str, str] = {}
            for i, t in enumerate(plan["steps"]):
                tt, ty = t["task_type"], t["type"]
                if tt == "model":
                    sid = t["stage_id"]
                    required_groups = {
                        parameter_groups[tid]
                        for tid in inputs_of.get((sid, ty), [])
                        if tid in parameter_groups
                    }
                    for gid in required_groups - unsharded:
                        errors.append(  # noqa: PERF401
                            f"rank{r} #{i}: stage {sid} uses unsharded group {gid} before UNSHARD"
                        )
                elif tt == "fsdp":
                    gid = t["fsdp_group_id"]
                    buf = gbuf.get(gid)
                    if ty == "UNSHARD":
                        if buf is not None and buf in occupant and occupant[buf] != gid:
                            errors.append(
                                f"rank{r} #{i}: UNSHARD {gid} в занятый буфер {buf} "
                                f"(жилец {occupant[buf]} не resharded)"
                            )
                        if buf is not None:
                            occupant[buf] = gid
                        unsharded.add(gid)
                    elif ty == "RESHARD":
                        if gid not in unsharded:
                            errors.append(
                                f"rank{r} #{i}: RESHARD несобранной группы {gid}"
                            )
                        unsharded.discard(gid)
                        if buf is not None and occupant.get(buf) == gid:
                            del occupant[buf]

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "n_errors": len(errors),
        "n_warnings": len(warnings),
    }
