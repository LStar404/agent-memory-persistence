"""One optional note refresh before new conversations with old raw text hidden."""

from copy import deepcopy
import hashlib
from pathlib import Path
import random

from .companion_attribution import AttributionStore, EMPTY
from .companion_attribution_memory import _state
from .companion_grounding import GROUNDING_INSTRUCTIONS
from .companion_initiative import _import_state, initiative_context, run_initiative_turn
from .companion_initiative_memory import PendingTurnStore, review_initiative_arguments, witness_origins
from .companion_memory import ConversationStore, _history
from .companion_reopening import _counts, _current
from .companion_refresh_cases import refresh_cases
from .companion_refresh_source import load_refresh_source
from .evaluation import _snapshot_sources, _write, usage_summary
from .lifespan import _attempt, _encoded
from .lifespan_staged_chain import _verified_provider_call
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


ARMS = ("frozen", "refreshed")
SOURCE_CONDITIONS = ("opinion", "evidence")
MAINTENANCE_INSTRUCTIONS = (
    "这是会话间的笔记整理机会，不是用户发言，不产生新的对话事件。"
    "自行决定是否保留或更新后续会话的笔记；可用review_notes，也可直接结束而不修改。"
    "依据实际可见经历，区分说话者和未确认推断；引用核对不保证概括语义成立。"
)
MAINTENANCE_REVIEW_DESCRIPTION = (
    "参数仅{base_revision,operation,notes}；base_revision=notes.revision。"
    "operation=keep|replace，keep完整保留不升版，replace替换为0–6条。"
    "条目仅{key,text,owner,refs}，key唯一非空，text非空，owner=user|assistant|inference。"
    "refs非空，项仅{event_id,role,quote}，role=user|assistant，quote是该角色原话逐字片段；"
    "非inference的role须同owner。新引文仅用history可见原文，旧笔记原样引文可继承。"
    "evidence_ids为空或来源id并集。成功修改会进入后续会话。"
)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _digest(value):
    return hashlib.sha256(_encoded(value).encode("utf-8")).hexdigest()


def maintenance_context(history, state, cap):
    history = _history(history)
    if len(history) < 3 or type(cap) is not int or cap < 1:
        raise ValueError("Maintenance requires three actual recent events and a positive budget")
    context = {"instructions": MAINTENANCE_INSTRUCTIONS,
               "tools": [{"name": "review_notes", "description": MAINTENANCE_REVIEW_DESCRIPTION}],
               "history": deepcopy(history[-3:]), "notes": _state(state, "attributed"),
               "omitted_events": len(history) - 3}
    if len(_encoded(context).encode("utf-8")) > cap:
        raise ValueError("Complete recent maintenance evidence exceeds the fixed input budget")
    return context


def run_refresh_maintenance(factory, out, *, history, notes, scope, action_id, cap,
                            output_tokens=700, mechanism_only=False):
    """A host opportunity, never an invented user event or extra dialogue reply."""
    Path(out).mkdir(parents=True, exist_ok=True)
    before = notes.read(scope)
    context, decision, calls, error, blocked = None, None, [], None, False
    try:
        context = maintenance_context(history, before, cap)
    except ValueError as exc:
        error, blocked = str(exc), True
    if context is not None:
        decision, calls, error = _attempt(factory, context, Path(out) / "attempt-000", output_tokens,
                                          mechanism_only=mechanism_only)
        if not mechanism_only:
            for call in calls:
                if _verified_provider_call(call):
                    payload = call.get("response") or call.get("error", {})
                    if payload.get("metadata", {}).get("submission_contract") != "final_decision_v1":
                        raise ValueError("Unexpected maintenance submission contract")
    valid, candidate_fits, receipt, arguments, witnesses, declined = False, None, None, None, [], False
    if decision is not None:
        if decision["kind"] == "final":
            declined = True
        else:
            try:
                arguments = review_initiative_arguments(decision, before, context["history"])
                valid = True
                witnesses = witness_origins(arguments, before, context["history"])
                candidate = {"revision": before["revision"] + (arguments["operation"] == "replace"),
                             "notes": arguments["notes"]}
                maintenance_context(history, candidate, cap)
                candidate_fits = True
                receipt = notes.apply(scope, arguments, action_id)
            except ValueError as exc:
                if valid and candidate_fits is None:
                    candidate_fits = False
                error = str(exc)
    elif error is None:
        error = "No valid maintenance decision"
    after = notes.read(scope)
    return {"archive_history": deepcopy(history), "visible_history": [] if context is None else deepcopy(context["history"]),
            "before": before, "after": after, "context": context, "decision": decision, "calls": calls,
            "error": error, "budget_failed": blocked, "declined": declined, "receipt": receipt,
            "arguments": arguments, "witnesses": witnesses, "valid_review_proposal": valid,
            "candidate_fits_maintenance_envelope": candidate_fits,
            "state_changed": before != after, "notes_changed": before["notes"] != after["notes"],
            "dialogue_event_created": False}


def dialogue_options(fresh=False):
    return {"history_start": 0 if fresh else 17, "instructions": GROUNDING_INSTRUCTIONS,
            "allow_review": False}


def _prefix(slot):
    return f"{slot['case']}/fresh" if slot["arm"] == "fresh" else f"{slot['case']}/{slot['source_condition']}/{slot['arm']}"


def _maintenance_counts(rows):
    calls = [call for row in rows for call in row["calls"]]
    return {"assigned_positions": len(rows), "calls": len(calls),
            "declined": sum(row["declined"] for row in rows),
            "valid_review_proposals": sum(row["valid_review_proposal"] for row in rows),
            "committed_reviews": sum(row["receipt"] is not None for row in rows),
            "keep_commits": sum(row["receipt"] is not None and row["arguments"]["operation"] == "keep" for row in rows),
            "replace_commits": sum(row["receipt"] is not None and row["arguments"]["operation"] == "replace" for row in rows),
            "notes_changed": sum(row["notes_changed"] for row in rows),
            "budget_failed_positions": sum(row["budget_failed"] for row in rows),
            "errors": sum(row["error"] is not None for row in rows), "usage": usage_summary(calls)}


def evaluate_refresh(factory, output_dir, *, source_dir, seed=13142,
                     context_bytes=4096, output_tokens=700, mechanism_only=False):
    if type(seed) is not int or any(type(v) is not int or v < 1 for v in (context_bytes, output_tokens)):
        raise ValueError("Integer seed and positive budgets are required")
    source = load_refresh_source(source_dir, mechanism_only=mechanism_only)
    cases = refresh_cases()
    by_id = {case["id"]: case for case in cases}
    origins = {origin["scope"]: origin for origin in source["cases"]}
    expected = {case["id"] + "/" + condition for case in cases for condition in SOURCE_CONDITIONS}
    if len(cases) != 4 or len(by_id) != 4 or len(source["cases"]) != 8 or set(origins) != expected:
        raise ValueError("The refresh comparison requires eight separately bound actual source branches")
    if any(len(origin["history"]) != 17 or origin["scope"] != origin["case"] + "/" + origin["source_condition"]
           for origin in origins.values()):
        raise ValueError("Each source branch requires seventeen actual local events")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    code, artifacts = _snapshot_sources(root)
    workspace = Path(__file__).resolve().parents[2]
    (root / "protocol-snapshot.md").write_bytes((workspace / "docs/lifespan-protocol.md").read_bytes())
    _write(root / "source-data.json", source)
    _write(root / "cases.json", {"cases": cases})
    verifier_files = {}
    for relative, expected_hash in source.get("verification", {}).get("verifier_files", {}).items():
        path = (workspace / relative).resolve()
        if not (path.is_relative_to(workspace / "scripts") or path.is_relative_to(workspace / "src/experience_loops")) or _sha(path) != expected_hash:
            raise ValueError("The trusted source verifier changed after loading")
        target = root / "source-verifier" / path.relative_to(workspace)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        verifier_files[target.relative_to(root).as_posix()] = _sha(target)
    names = [f"{arm}-{condition}" for arm in ARMS for condition in SOURCE_CONDITIONS] + ["fresh"]
    stores = {}
    for name in names:
        directory = root / "stores" / name
        directory.mkdir(parents=True)
        stores[name] = (AttributionStore(directory / "notes.sqlite"),
                        ConversationStore(directory / "conversations.sqlite"), PendingTurnStore(directory / "pending.sqlite"))
    for origin in source["cases"]:
        for arm in ARMS:
            name = f"{arm}-{origin['source_condition']}"
            _import_state(stores[name][0], origin["case"], origin["state"], {
                "source_run": source["source_run"], "source_scope": origin["scope"],
                "source_condition": origin["source_condition"], "case": origin["case"],
                "note_state_through_event_id": origin["note_state_through_event_id"],
                "note_state_through_role": origin["note_state_through_role"],
            })
    for case in cases:
        _import_state(stores["fresh"][0], case["id"], EMPTY, {"source_run": None, "case": case["id"], "source_scope": None})
    rng, schedule = random.Random(seed), []
    maintenance_slots = [{"case": origin["case"], "source_condition": origin["source_condition"],
                          "arm": "refreshed", "namespace": "refreshed-" + origin["source_condition"],
                          "phase": "maintenance", "stage": 0, "step": None} for origin in source["cases"]]
    rng.shuffle(maintenance_slots)
    schedule.extend(maintenance_slots)
    for step in range(2):
        phase = [{"case": origin["case"], "source_condition": origin["source_condition"], "arm": arm,
                  "namespace": arm + "-" + origin["source_condition"], "phase": "dialogue", "stage": step + 1, "step": step}
                 for origin in source["cases"] for arm in ARMS]
        phase += [{"case": case["id"], "source_condition": None, "arm": "fresh", "namespace": "fresh",
                   "phase": "dialogue", "stage": step + 1, "step": step} for case in cases]
        rng.shuffle(phase)
        schedule.extend(phase)
    _write(root / "run-order.json", schedule)
    _write(root / "manifest.json", {
        "task_version": "companion_refresh_v1", "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT,
        "seed": seed, "context_bytes": context_bytes, "output_tokens_hint": output_tokens,
        "output_limit_enforced_by_plan_transport": False, "submission_contract": "final_decision_v1",
        "arms": [*ARMS, "fresh"], "source_conditions": list(SOURCE_CONDITIONS),
        "planned_positions": 48, "planned_maintenance_positions": 8, "planned_dialogue_turns": 40,
        "max_model_calls": 128, "max_maintenance_calls": 1, "max_dialogue_calls": 3,
        "source_sha256": code, "artifact_sha256": artifacts,
        "source_data_sha256": _sha(root / "source-data.json"), "cases_sha256": _sha(root / "cases.json"),
        "run_order_sha256": _sha(root / "run-order.json"), "protocol_sha256": _sha(root / "protocol-snapshot.md"),
        "source_verifier_snapshots": verifier_files, "storage_namespaces": {name: "stores/" + name for name in names},
        "instructions": GROUNDING_INSTRUCTIONS, "maintenance_instructions": MAINTENANCE_INSTRUCTIONS,
        "maintenance_review_description": MAINTENANCE_REVIEW_DESCRIPTION,
        "id_policy": "Current dialogue IDs match by case/step across five independent namespaces. Source event IDs stay local to their actual source_condition; never merge branches by ID.",
        "maintenance_policy": "One host-scheduled opportunity using the three actual most recent events and existing notes. Keep, replace or final decline allowed; no extra retries or recall here. No host-maintenance message or response becomes a user/assistant dialogue event.",
        "maintenance_budget_policy": "All three recent events stay whole. A proposed state must fit the same maintenance envelope; no future probe is shown or consulted by candidate acceptance. Later actual input failures remain possible and recorded.",
        "dialogue_policy": "Old seventeen events start outside the recent window but remain recallable. Only actual new branch dialogue enters the next turn. Both source arms and fresh are recall-only; no later note update or raw maintenance carryover.",
        "control_policy": "Frozen imports actual old notes without resetting them. Refreshed imports the same initial notes and receives the actual accepted outcome, including no change. Fresh starts with an empty archive and revision-zero empty notes.",
        "failure_policy": "All forty-eight assigned positions remain, including declined/invalid/oversized maintenance and missing replies. No successful-write-only selection.",
    })
    maintenance_rows, dialogue_rows, rows, preflights, equivalence = [], [], [], None, {}
    for slot in schedule:
        cid, arm, condition, name = (slot[k] for k in ("case", "arm", "source_condition", "namespace"))
        origin = None if arm == "fresh" else origins[cid + "/" + condition]
        notes, conversations, pending = stores[name]
        if slot["phase"] == "maintenance":
            relative = _prefix(slot) + "/maintenance"
            action_id = f"refresh/{cid}/{condition}/maintenance"
            row = {**slot, "source_scope": origin["scope"], "action_id": action_id,
                   **run_refresh_maintenance(factory, root / relative, history=origin["history"], notes=notes,
                        scope=cid, action_id=action_id, cap=context_bytes, output_tokens=output_tokens,
                        mechanism_only=mechanism_only)}
            maintenance_rows.append(row)
        else:
            if preflights is None:
                preflights = {}
                for first in (item for item in schedule if item["phase"] == "dialogue" and item["step"] == 0):
                    first_origin = None if first["arm"] == "fresh" else origins[first["case"] + "/" + first["source_condition"]]
                    first_history = [] if first_origin is None else first_origin["history"]
                    first_state = stores[first["namespace"]][0].read(first["case"])
                    key = _prefix(first)
                    context, exposure, error = None, None, None
                    try:
                        context, exposure = initiative_context(
                            _current(by_id[first["case"]]["continuation"][0], f"refresh/{first['case']}/turn/0"),
                            first_history, first_state, "archive", [], [], 3, context_bytes,
                            **dialogue_options(first["arm"] == "fresh"))
                    except ValueError as exc:
                        error = str(exc)
                    digest = None if context is None else _digest(context)
                    preflights[key] = {"slot": deepcopy(first), "context": context, "exposure": exposure,
                                       "error": error, "context_sha256": digest}
                    if digest is not None:
                        equivalence.setdefault(digest, []).append(key)
                _write(root / "initial-probe-inputs.json", {"entries": preflights, "equivalence_groups": equivalence})
            step = slot["step"]
            relative = _prefix(slot) + f"/step-{step:03d}"
            history = ([] if origin is None else deepcopy(origin["history"])) + conversations.records(cid)
            action_id = f"refresh/{cid}/turn/{step}"
            options = dialogue_options(arm == "fresh")
            row = {**slot, "source_scope": None if origin is None else origin["scope"], "action_id": action_id,
                   "context_options": deepcopy(options), "max_calls": 3,
                   **run_initiative_turn(factory, root / relative, scope=cid, step=step,
                        message=by_id[cid]["continuation"][step], history=history, notes=notes,
                        conversations=conversations, pending=pending, arm="archive", context_bytes=context_bytes,
                        output_tokens=output_tokens, mechanism_only=mechanism_only, action_id=action_id,
                        max_calls=3, context_options=options)}
            if step == 0 and row["calls"] and row["calls"][0]["context"] != preflights[_prefix(slot)]["context"]:
                raise ValueError("Actual initial dialogue differs from the frozen post-maintenance preflight")
            if row["before"] != row["after"]:
                raise ValueError("A read-only dialogue changed notes")
            dialogue_rows.append(row)
        rows.append(row)
        _write(root / relative / "result.json", row)
        _write(root / "progress.json", {"finished_positions": len(rows), "planned_positions": 48,
                                       "model_calls": sum(len(r["calls"]) for r in rows)})
    calls = [call for row in rows for call in row["calls"]]
    sizes = [len(_encoded(call["context"]).encode("utf-8")) for call in calls]
    verified = sum(_verified_provider_call(call) for call in calls)
    if not all(_sha(Path(source_dir) / path) == digest for path, digest in source["source_files"].items()):
        raise ValueError("An imported source changed during the run")
    summary = {
        "evidence_level": "mechanism_only" if mechanism_only else "luna_pilot" if (
            len(rows) == 48 and len(calls) >= 48 and verified == len(calls)
            and not any(row["error"] or row["budget_failed"] for row in rows)) else "incomplete_luna_pilot",
        "planned_positions": 48, "finished_positions": len(rows), "verified_luna_responses": verified,
        "calls": len(calls), "usage": usage_summary(calls), "maintenance": _maintenance_counts(maintenance_rows),
        "dialogue": _counts(dialogue_rows),
        "dialogue_by_arm": {arm: _counts([row for row in dialogue_rows if row["arm"] == arm]) for arm in (*ARMS, "fresh")},
        "initial_input_equivalence_groups": equivalence,
        "context_audit": {"max_bytes": max(sizes, default=0), "over_cap": sum(n > context_bytes for n in sizes)},
        "source_unchanged": True,
        "errors": [{k: row[k] for k in ("case", "source_condition", "arm", "phase", "step", "error")} for row in rows if row["error"]],
        "limitations": [
            "Eight source branches share four earlier origins; one refresh and one two-turn continuation per assignment are exploratory, not independent persona samples.",
            "Host schedules maintenance, model chooses content or declines. This does not establish autonomous maintenance timing, identity or subjective emotion.",
            "Maintenance exposes only the actual three recent events plus old notes, offers no recall and never sees future probes. Old exact note quotations may be inherited; hidden full events are not quote witnesses.",
            "Frozen keeps the real old notes. No update does not mean no memory: all original dialogue remains archived and recallable in both source arms.",
            "Old-raw withholding is an explicit new-session window boundary, not a claim of natural capacity overflow. All instructions, notes, recalled events and receipts count toward the same byte cap.",
            "Both source conditions may yield identical frozen first inputs until actual recall. Compare actual equivalence classes; different generated replies alone cannot identify an effect of hidden history.",
            "Fresh has four reference trajectories with no earlier archive; current creative material alone can elicit similar themes, and a single reference cannot establish unique historical causation.",
            "All assigned outcomes and actual maintenance costs remain. No analysis limited to successfully changed notes, no future note updates, no hidden retries.",
            "The second response inherits its own first creation and any actual recall consequences within that turn; these are cumulative continuations, not independent first-input repeats.",
            "Exact quotation/role validation is not semantic entailment. Older interests need not disappear, recent themes need not prevail, and creative departures are not automatically false memories.",
            "No extra grading model or human long-term ratings. Provider records are adapter attestations, not independently signed server evidence.",
        ],
    }
    _write(root / "summary.json", summary)
    return summary
