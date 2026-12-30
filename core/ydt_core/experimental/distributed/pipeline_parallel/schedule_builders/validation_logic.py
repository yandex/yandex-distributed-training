"""Tensor lifetime, contributions, coverage and ordered P2P validation.

The execution pass supports FORWARD/BACKWARD. The shared document validator
handles unsupported stages and explicitly defers semantic checks for GRAD_W.
PARAM lifetimes belong to the FSDP validator. End-of-schedule reclamation is
reported separately from execution errors; the external/planner adapter retains
its requirement to reclaim non-scalar, non-input intermediate tensors.
"""

from __future__ import annotations

import collections
import json
from typing import TYPE_CHECKING, Any, TypedDict, cast

if TYPE_CHECKING:
    from collections.abc import Iterator
    from os import PathLike


class LogicValidationResult(TypedDict):
    ok: bool
    errors: list[str]
    n_errors: int


class ExecutionValidationResult(LogicValidationResult):
    reclamation_errors: list[str]


class PolicyValidationResult(LogicValidationResult):
    warnings: list[str]
    n_warnings: int


type InstanceKey = tuple[int, int | None]

MAX_MISSING_EXAMPLES = 20

PER_MBS_SOURCES = {"FWD_OUTPUT", "BWD_OUTPUT", "ACTIVATION", "GRAD_W_ACTIVATION"}
FREEABLE_SOURCES = {"FWD_OUTPUT", "BWD_OUTPUT", "ACTIVATION", "GRAD_W_ACTIVATION"}
ACCUM_OK_SOURCES = {"GRAD", "BWD_OUTPUT"}  # + any P2P output
# non-accumulator freeable sources: each generation has exactly one producer,
# and a recompute must re-produce it via the SAME stage.
NONACC_SOURCES = {"FWD_OUTPUT", "ACTIVATION", "GRAD_W_ACTIVATION"}
SKIP_SOURCES = {"PARAM"}  # always-available weights

FORWARD_TYPES = {"FORWARD"}  # may run >1x per mbs (recompute)
ONCE_TYPES = {"BACKWARD"}  # must run exactly once per mbs
MODEL_TYPES = FORWARD_TYPES | ONCE_TYPES

_MODEL = "model"
_P2P = "p2p"
_FSDP = "fsdp"
_DROP = "drop_tensor"


class Meta:
    """Lightweight view over the meta JSON (no ydt imports).

    src accepts a metadata document or a path.
    """

    def __init__(self, src: dict[str, Any] | str | PathLike[str]) -> None:
        if isinstance(src, dict):
            doc = src
        else:
            with open(src) as stream:
                doc = json.load(stream)
        self.tensors: dict[str, dict[str, Any]] = doc[
            "tensors"
        ]  # str(id) -> tensor dict
        self.stages: dict[str, dict[str, Any]] = doc[
            "stages"
        ]  # "sid|TYPE" -> stage dict

    def tensor(self, tid: int) -> dict[str, Any]:
        return self.tensors[str(tid)]

    def source(self, tid: int) -> str:
        return cast("str", self.tensors[str(tid)]["source"])

    def numel(self, tid: int) -> int:
        return cast("int", self.tensors[str(tid)]["numel"])

    def is_input(self, tid: int) -> bool:
        return bool(self.tensors[str(tid)].get("is_input", False))

    def stage(self, stage_id: str, stage_type: str) -> dict[str, Any] | None:
        return self.stages.get(f"{stage_id}|{stage_type}")

    def stage_tensor_ids(
        self, stage_id: str, stage_type: str, which: str
    ) -> Iterator[tuple[str, int]]:
        """Yield (source, tid) for tensor $refs in inputs/outputs_meta_dict."""
        sm = self.stage(stage_id, stage_type)
        if sm is None:
            return
        for src, lst in sm.get(which, {}).items():
            for ref in lst:
                if isinstance(ref, dict) and ref.get("$ref") == "tensor":
                    yield src, ref["id"]


class Inst:
    __slots__ = (
        "consumed",
        "external",
        "live",
        "numel",
        "produced",
        "producer_sid",
        "source",
        "usage_count",
    )

    def __init__(self, source: str, external: bool, numel: int) -> None:
        # External seeds (no producer anywhere) start already-available: this is
        # the dataloader inputs for forward and the loss-grad seed (dL/dL=1) for
        # backward — both are consumed but produced by no stage.
        self.produced = external
        self.live = external
        self.source = source
        self.external = external
        self.numel = numel
        self.consumed = False  # consumed since the last producing write (this gen)
        self.usage_count = 0
        self.producer_sid: str | None = (
            None  # stage_id that produced the current generation
        )


class ScheduleValidator:
    def __init__(self, meta: Meta, schedule: dict[str, Any]) -> None:
        self.meta = meta
        self.sched = schedule
        self.errors: list[str] = []
        self.reclamation_errors: list[str] = []

    def _err(self, rank: int, step: int, task: dict[str, Any], reason: str) -> None:
        ttype = task.get("type") if isinstance(task, dict) else "?"
        self.errors.append(f"[rank {rank} step {step} {ttype}] {reason}")

    # -- instance key helpers -------------------------------------------------
    def _key(self, src: str, tid: int, mbs: int | None) -> InstanceKey:
        return (tid, None) if src == "GRAD" else (tid, mbs)

    def _inst(self, state: dict[InstanceKey, Inst], key: InstanceKey, src: str) -> Inst:
        inst = state.get(key)
        if inst is None:
            t = self.meta.tensor(key[0])
            external = bool(t.get("is_input")) or t.get("producer_stage") is None
            inst = Inst(src or t["source"], external, t["numel"])
            state[key] = inst
        return inst

    # -- per-rank simulation --------------------------------------------------
    def _sim_rank(self, rank: int, steps: list[dict[str, Any]]) -> None:  # noqa: PLR0912, PLR0915
        state: dict[InstanceKey, Inst] = {}
        reduced: set[InstanceKey] = set()

        def produce(
            key: InstanceKey,
            src: str,
            is_p2p: bool,
            producer_sid: str | None,
            rank_: int,
            step_: int,
            task_: dict[str, Any],
        ) -> None:
            inst = self._inst(state, key, src)
            if inst.live:  # second+ write to a live tensor == accumulation
                if not (is_p2p or inst.source in ACCUM_OK_SOURCES):
                    self._err(
                        rank_,
                        step_,
                        task_,
                        f"illegal accumulation into live tensor {key} "
                        f"(source={inst.source}); only P2P outputs and "
                        f"GRAD/BWD_OUTPUT may accumulate — a live "
                        f"{inst.source} must be dropped before re-producing",
                    )
                elif inst.consumed:
                    # (1) accumulator completeness: a contribution added AFTER a
                    # consumer already read => that consumer saw a partial sum.
                    self._err(
                        rank_,
                        step_,
                        task_,
                        f"accumulator {key} (source={inst.source}) written after "
                        f"being consumed — a consumer read a partial accumulation "
                        f"(all contributions must precede any read)",
                    )
            # (3) recompute consistency: a non-accumulator freeable instance must
            # always be (re)produced by the same stage across recomputes.
            if producer_sid is not None and inst.source in NONACC_SOURCES:
                if inst.producer_sid is not None and inst.producer_sid != producer_sid:
                    self._err(
                        rank_,
                        step_,
                        task_,
                        f"tensor {key} (source={inst.source}) produced by two "
                        f"different stages ({inst.producer_sid} then {producer_sid})"
                        f" — a recompute must re-run the same stage",
                    )
                inst.producer_sid = producer_sid
            if not inst.live or not (is_p2p or inst.source == "GRAD"):
                inst.usage_count = 0
            inst.produced = True
            inst.live = True
            inst.consumed = False  # fresh contribution/generation

        def consume(
            key: InstanceKey,
            src: str,
            rank_: int,
            step_: int,
            task_: dict[str, Any],
            what: str,
        ) -> None:
            inst = self._inst(state, key, src)  # external seeds auto-start live
            if not inst.live:
                why = (
                    "never produced"
                    if not inst.produced
                    else "dropped and not recomputed (use-after-free)"
                )
                self._err(
                    rank_,
                    step_,
                    task_,
                    f"{what} of tensor {key} (source={src}) that is not live: {why}",
                )
            inst.consumed = True
            inst.usage_count += 1

        for step, task in enumerate(steps):
            tt = task.get("task_type")
            if tt == _MODEL:
                sid, stype, mbs = (
                    task["stage_id"],
                    task["type"],
                    task["micro_batch_idx"],
                )
                for src, tid in self.meta.stage_tensor_ids(
                    sid, stype, "inputs_meta_dict"
                ):
                    if src in SKIP_SOURCES:
                        continue
                    consume(self._key(src, tid, mbs), src, rank, step, task, "input")
                for src, tid in self.meta.stage_tensor_ids(
                    sid, stype, "outputs_meta_dict"
                ):
                    if src in SKIP_SOURCES:
                        continue
                    produce(self._key(src, tid, mbs), src, False, sid, rank, step, task)
                # Model stages release inputs after registering outputs unless the
                # runner delegates lifetimes to explicit free events.
                if not self.sched.get("enable_free_events", False):
                    for src, tid in self.meta.stage_tensor_ids(
                        sid, stype, "inputs_meta_dict"
                    ):
                        if src in SKIP_SOURCES:
                            continue
                        inst = self._inst(state, self._key(src, tid, mbs), src)
                        tensor = self.meta.tensor(tid)
                        consumers = tensor.get("consumer_stages", [])
                        scalar = not consumers and not tensor.get("shape", [])
                        if not scalar and inst.usage_count >= len(consumers):
                            inst.live = False
                            inst.usage_count = 0
            elif tt == _P2P:
                for tid, mbs in task.get("send_tensors") or []:
                    if str(tid) not in self.meta.tensors:
                        continue  # already reported by structural pass
                    consume((tid, mbs), self.meta.source(tid), rank, step, task, "send")
                for tid, mbs in task.get("recv_tensors") or []:
                    if str(tid) not in self.meta.tensors:
                        continue
                    produce(
                        (tid, mbs), self.meta.source(tid), True, None, rank, step, task
                    )
            elif tt == _DROP:
                for tid, mbs in task.get("tensors_to_drop") or []:
                    if str(tid) not in self.meta.tensors:
                        continue
                    src = self.meta.source(tid)
                    key = (tid, mbs)
                    if src not in FREEABLE_SOURCES:
                        self._err(
                            rank,
                            step,
                            task,
                            f"dropping non-freeable tensor {key} (source={src})",
                        )
                        continue
                    inst = self._inst(state, key, src)
                    if not inst.produced:
                        self._err(
                            rank,
                            step,
                            task,
                            f"drop of tensor {key} that was never produced",
                        )
                    elif not inst.live:
                        self._err(
                            rank,
                            step,
                            task,
                            f"double-drop of tensor {key} (already dropped)",
                        )
                    else:
                        inst.live = False
            elif tt == _FSDP:
                if task["type"] == "REDUCE":
                    # Runtime releases accumulated gradient storage after REDUCE.
                    for tid, _mbs in task.get("tensor_ids") or []:
                        if str(tid) not in self.meta.tensors:
                            continue
                        consume(
                            (tid, None),
                            self.meta.source(tid),
                            rank,
                            step,
                            task,
                            "reduce",
                        )
                        key = (tid, None)
                        reduced.add(key)
                        state[key].live = False
                # UNSHARD/RESHARD operate on PARAM (always-available): skip.
            # else: unknown task_type -> structural validator's job.

        # end-state: every freeable, produced, >1-numel, non-input instance dropped
        for key, inst in state.items():
            if key in reduced and inst.live:
                self.errors.append(
                    f"[rank {rank} end] gradient {key} has unreduced contributions"
                )
            if (
                inst.live
                and inst.source in FREEABLE_SOURCES
                and inst.numel > 1
                and not inst.external
            ):
                self.reclamation_errors.append(
                    f"[rank {rank} end] tensor {key} (source={inst.source}, "
                    f"numel={inst.numel}) still live at end of schedule — "
                    f"all freeable non-scalar tensors must be dropped"
                )

    def _check_coverage(self) -> None:
        """Check every meta model stage runs for every microbatch.

        BACKWARD
        exactly once per mbs (running twice would double-count gradients),
        FORWARD at least once (recompute may add extra runs).
        """
        n_mb = self.sched.get("n_microbatches")
        if not n_mb:
            return
        runs: collections.Counter[tuple[str, str, int]] = (
            collections.Counter()
        )  # (stage_id, type, mbs) -> count
        for plan in self.sched["rank_plans"]:
            steps = plan["steps"]
            for t in steps:
                if t.get("task_type") == _MODEL:
                    runs[(t["stage_id"], t["type"], t["micro_batch_idx"])] += 1
        # occurrences of unexpected multiplicity
        for (sid, typ, mbs), c in runs.items():
            if typ in ONCE_TYPES and c != 1:
                self.errors.append(
                    f"[coverage] stage {sid}|{typ} mbs {mbs} runs {c}x "
                    f"(must run exactly once — repeating it double-counts gradients)"
                )
        # missing meta model stages for some microbatch
        missing = 0
        for key, sm in self.meta.stages.items():
            typ = sm["stage_type"]
            if typ not in MODEL_TYPES:
                continue
            sid = key.rsplit("|", 1)[0]
            for mbs in range(n_mb):
                if (sid, typ, mbs) not in runs:
                    missing += 1
                    if missing <= MAX_MISSING_EXAMPLES:
                        self.errors.append(
                            f"[coverage] meta stage {sid}|{typ} never runs for "
                            f"micro_batch {mbs} (schedule omits it)"
                        )
        if missing > MAX_MISSING_EXAMPLES:
            self.errors.append(
                f"[coverage] ... and {missing - MAX_MISSING_EXAMPLES} more missing (stage, mbs)"
            )

    def validate(self) -> list[str]:
        steps_by_rank = [plan["steps"] for plan in self.sched["rank_plans"]]
        n_chunks = self.sched.get("n_chunks")
        if n_chunks is not None and len(steps_by_rank) != n_chunks:
            self.errors.append(
                f"n_chunks={n_chunks} but rank_plans has {len(steps_by_rank)} ranks"
            )
        # referenced stage/tensor ids exist in meta
        for rank, steps in enumerate(steps_by_rank):
            for step, task in enumerate(steps):
                if (task.get("task_type") == _MODEL) and (
                    self.meta.stage(task["stage_id"], task["type"]) is None
                ):
                    self._err(
                        rank,
                        step,
                        task,
                        f"stage_id {task['stage_id']}|{task['type']} not in meta",
                    )
                for field in (
                    "send_tensors",
                    "recv_tensors",
                    "tensors_to_drop",
                    "tensor_ids",
                ):
                    for pair in task.get(field) or []:
                        tid = pair[0]
                        if str(tid) not in self.meta.tensors:
                            self._err(
                                rank,
                                step,
                                task,
                                f"tensor_id {tid} ({field}) not in meta",
                            )
        self.errors.extend(validate_p2p(self.sched)["errors"])
        self._check_coverage()
        for rank, steps in enumerate(steps_by_rank):
            self._sim_rank(rank, steps)
        return self.errors


def validate_p2p(schedule: dict[str, Any]) -> LogicValidationResult:
    """Check ordered channel matching independently of model-stage semantics."""
    errors: list[str] = []
    # Ordered transport/tensor signatures must match on both ends of a channel.
    sends: collections.defaultdict[tuple[int, int], list[tuple[str, int, int]]] = (
        collections.defaultdict(list)
    )  # (a,b) -> [(transport,tid,mbs)...]
    recvs: collections.defaultdict[tuple[int, int], list[tuple[str, int, int]]] = (
        collections.defaultdict(list)
    )  # (a,b) -> [(transport,tid,mbs)...] (a=peer sender)
    for rank, plan in enumerate(schedule["rank_plans"]):
        steps = plan["steps"]
        for task in steps:
            if task.get("task_type") != _P2P:
                continue
            peer = task["peer_rank"]
            transport = "yccl" if task["type"].startswith("YCCL_") else "nccl"
            for pair in task.get("send_tensors") or []:
                sends[(rank, peer)].append((transport, pair[0], pair[1]))
            for pair in task.get("recv_tensors") or []:
                recvs[(peer, rank)].append((transport, pair[0], pair[1]))
    for key in set(sends) | set(recvs):
        a, b = key
        s, r = sends.get(key, []), recvs.get(key, [])
        if s != r:
            errors.append(
                f"[p2p {a}->{b}] SEND/RECV mismatch: {len(s)} sends vs "
                f"{len(r)} recvs"
                + (
                    ""
                    if len(s) != len(r)
                    else f"; first differing pair "
                    f"{next((x for x, y in zip(s, r, strict=True) if x != y), None)}"
                )
            )

    return {"ok": not errors, "errors": errors, "n_errors": len(errors)}


def validate_execution_logic(
    meta_src: dict[str, Any] | str | PathLike[str], exp: dict[str, Any]
) -> ExecutionValidationResult:
    """Check execution correctness and report reclamation policy separately."""
    validator = ScheduleValidator(Meta(meta_src), exp)
    errors = validator.validate()
    return {
        "ok": not errors,
        "errors": errors,
        "n_errors": len(errors),
        "reclamation_errors": validator.reclamation_errors,
    }


def validate_logic(
    meta_src: dict[str, Any] | str | PathLike[str], exp: dict[str, Any]
) -> LogicValidationResult:
    """Validate execution and the external/planner end-reclamation requirement."""
    result = validate_execution_logic(meta_src, exp)
    errors = result["errors"] + result["reclamation_errors"]
    return {"ok": not errors, "errors": errors, "n_errors": len(errors)}
