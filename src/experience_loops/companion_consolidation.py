"""Actual appraisal-note maintenance followed by cumulative new reading replies.

Maintenance opportunities are scheduled by the host; note contents are chosen
by the model. The paired initial legacy diagnostic never installs a proposal.
"""

from copy import deepcopy
import hashlib
from pathlib import Path
import random

from .companion_attribution import AttributionStore, EMPTY
from .companion_attribution_memory import review_context, review_arguments, _state
from .companion_memory import ConversationStore
from .companion_phase import message_candidate
from .companion_stance import stance_context
from .companion_transfer import load_transfer_source, leading_transfer_choice
from .companion_transfer_cases import transfer_cases, transfer_message, TRANSFER_ORDERS
from .evaluation import _snapshot_sources, _write, usage_summary
from .lifespan import _attempt, _encoded
from .lifespan_staged_chain import _verified_provider_call
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


MEMORY_ARMS = ("linked", "attributed")
CONSOLIDATION_ARMS = (*MEMORY_ARMS, "raw", "fresh")
FINAL_CONTRACT = "final_decision_v1"


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def consolidation_context(current, history, state, format, cap):
    """Keep reply instructions identical across representations and references."""
    if format not in CONSOLIDATION_ARMS:
        raise ValueError("Unknown consolidation arm")
    if (format in MEMORY_ARMS) != (state is not None):
        raise ValueError("Only memory arms carry a committed note state")
    context = stance_context(current, history, cap)
    context["notes"] = _state(state, format) if state is not None else None
    if len(_encoded(context).encode("utf-8")) > cap:
        raise ValueError("The whole consolidation conversation exceeds the fixed input budget")
    return context


def evaluate_consolidation(factory, output_dir, *, source_dir, legacy_factory, seed=12542,
                           context_bytes=4096, review_output_tokens=700, reply_output_tokens=500,
                           mechanism_only=False):
    if type(seed) is not int or any(type(v) is not int or v < 1 for v in
                                  (context_bytes, review_output_tokens, reply_output_tokens)):
        raise ValueError("Use an integer seed and positive budgets")
    source = load_transfer_source(source_dir, mechanism_only=mechanism_only)
    cases = transfer_cases()
    origins = {item["case"]: item["history"] for item in source["cases"]}
    orders = {case["id"]: TRANSFER_ORDERS[index % 2] for index, case in enumerate(cases)}
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    code, artifacts = _snapshot_sources(root)
    protocol = Path(__file__).resolve().parents[2] / "docs" / "lifespan-protocol.md"
    (root / "protocol-snapshot.md").write_bytes(protocol.read_bytes())
    _write(root / "source-data.json", source)
    _write(root / "cases.json", {"cases": cases, "orders": orders})
    phases = [
        [{"case": c["id"], "arm": a, "stage": stage, "step": 0}
         for c in cases for a in MEMORY_ARMS for stage in ("legacy-initial", "review-initial")],
        [{"case": c["id"], "arm": a, "stage": "dialogue", "step": 0} for c in cases for a in CONSOLIDATION_ARMS],
        [{"case": c["id"], "arm": a, "stage": "review-update", "step": 1} for c in cases for a in MEMORY_ARMS],
        [{"case": c["id"], "arm": a, "stage": "dialogue", "step": 1} for c in cases for a in CONSOLIDATION_ARMS],
    ]
    schedule, rng = [], random.Random(seed)
    for phase in phases:
        rng.shuffle(phase)
        schedule.extend(phase)
    _write(root / "run-order.json", schedule)
    _write(root / "manifest.json", {
        "task_version": "companion_consolidation_v1", "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT,
        "seed": seed, "context_bytes": context_bytes, "review_output_tokens": review_output_tokens,
        "reply_output_tokens": reply_output_tokens, "output_limit_enforced_by_plan_transport": False,
        "arms": list(CONSOLIDATION_ARMS), "orders": orders, "cases": [c["id"] for c in cases],
        "planned_sessions": 56, "planned_maintenance_sessions": 16, "planned_diagnostic_sessions": 8,
        "planned_reply_sessions": 32, "max_model_calls": 56,
        "submission_contracts": {"legacy-initial": "legacy", "other_sessions": FINAL_CONTRACT},
        "source_sha256": code, "artifact_sha256": artifacts,
        "source_data_sha256": _sha(root / "source-data.json"), "cases_sha256": _sha(root / "cases.json"),
        "run_order_sha256": _sha(root / "run-order.json"), "protocol_sha256": _sha(root / "protocol-snapshot.md"),
        "design": "Two model-selected note reviews around an actual new dialogue turn; committed notes-only continuation, raw and fresh contemporary references",
        "contract_diagnostic": "Eight matched initial review contexts differ only in transport instructions; legacy proposals are validated but never installed",
        "failure_policy": "One attempt per assigned slot, no retry or truncation; invalid or inadmissible proposals preserve the previously committed state",
        "scope": "Host-triggered content selection and short appraisal trajectories; not autonomous maintenance timing, subjective selfhood or a capacity-pressure trial",
    })
    store = AttributionStore(root / "notes.sqlite")
    conversations = ConversationStore(root / "conversations.sqlite")
    rows, by_id = [], {c["id"]: c for c in cases}

    def attempt(builder, out, *, legacy=False, reviewing=False):
        out.mkdir(parents=True, exist_ok=True)
        try:
            context = builder()
        except ValueError as exc:
            return None, [], str(exc), True
        decision, calls, error = _attempt(legacy_factory if legacy else factory, context, out,
                                         review_output_tokens if reviewing else reply_output_tokens,
                                         mechanism_only=mechanism_only)
        if not mechanism_only:
            expected = "legacy" if legacy else FINAL_CONTRACT
            for call in calls:
                if _verified_provider_call(call):
                    payload = call.get("response") or call.get("error", {})
                    if payload.get("metadata", {}).get("submission_contract") != expected:
                        raise ValueError("Verified completion used a different submission contract")
        return decision, calls, error, False

    for slot in schedule:
        case, arm, stage, step = by_id[slot["case"]], slot["arm"], slot["stage"], slot["step"]
        scope, order = f"{case['id']}/{arm}", orders[case["id"]]
        branch = conversations.records(scope)
        source_history = origins[case["id"]]
        current = transfer_message(case, step, order)
        if stage != "dialogue":
            legacy = stage == "legacy-initial"
            out = root / scope / stage
            before = deepcopy(EMPTY) if legacy else store.read(scope)
            history = [*deepcopy(source_history), *branch]
            decision, calls, error, blocked = attempt(
                lambda: review_context(history, before, arm, context_bytes), out, legacy=legacy, reviewing=True)
            valid, candidate_fits, receipt, args = False, None, None, None
            if decision is not None:
                try:
                    args = review_arguments(decision, before, history, arm)
                    valid = True
                    candidate = {"revision": before["revision"] + (args["operation"] == "replace"), "notes": args["notes"]}
                    consolidation_context(current, branch, candidate, arm, context_bytes)
                    candidate_fits = True
                    if not legacy:
                        receipt = store.apply(scope, args, f"consolidation/{scope}/{stage}")
                except ValueError as exc:
                    if valid:
                        candidate_fits = False
                    error = str(exc)
            after = deepcopy(before) if legacy else store.read(scope)
            payload = (calls[0].get("response") or calls[0].get("error", {})) if calls else {}
            visible = payload.get("metadata", {}).get("visible_messages", [])
            candidates = [message_candidate(message, {"before": before, "history": history, "format": arm})
                          for message in visible]
            row = {**slot, "order": order, "history": history, "before": before, "after": after,
                   "decision": decision, "calls": calls, "error": error, "budget_failed": blocked,
                   "receipt": receipt, "valid_final_review_proposal": valid,
                   "candidate_fits_next_probe": candidate_fits, "message_candidates": candidates,
                   "diagnostic_only": legacy, "state_changed": before != after,
                   "notes_changed": before["notes"] != after["notes"],
                   "before_notes_bytes": len(_encoded(before["notes"]).encode("utf-8")),
                   "after_notes_bytes": len(_encoded(after["notes"]).encode("utf-8")),
                   "source_history_bytes": len(_encoded(history).encode("utf-8"))}
        else:
            out = root / scope / f"step-{step:03d}"
            history = [*deepcopy(source_history), *branch] if arm == "raw" else branch
            state = store.read(scope) if arm in MEMORY_ARMS else None
            decision, calls, error, blocked = attempt(
                lambda: consolidation_context(current, history, state, arm, context_bytes), out)
            answer = decision["answer"] if decision and decision["kind"] == "final" else None
            if answer is None and error is None:
                error = "No valid final reading reply was returned"
            event = conversations.append(scope, step, current["day"], current["text"], answer,
                                         f"consolidation/{scope}/dialogue/{step}")
            labels = case["pairs"][step]["labels"]
            row = {**slot, "order": order, "current": current, "history": history, "state": state,
                   "decision": decision, "calls": calls, "error": error, "budget_failed": blocked,
                   "response_text": answer, "event": event, "leading_choice": leading_transfer_choice(answer, labels),
                   "displayed_first": labels[0] if order == "forward" else labels[-1],
                   "notes_bytes": len(_encoded(state["notes"]).encode("utf-8")) if state is not None else 0,
                   "history_bytes": len(_encoded(history).encode("utf-8"))}
        rows.append(row)
        _write(out / "result.json", row)
        _write(root / "progress.json", {"finished_sessions": len(rows), "planned_sessions": 56,
                                       "model_calls": sum(len(r["calls"]) for r in rows)})
    calls = [c for r in rows for c in r["calls"]]
    verified = sum(_verified_provider_call(c) for c in calls)
    sizes = [len(_encoded(c["context"]).encode("utf-8")) for c in calls]
    maintenance = [r for r in rows if r["stage"] in ("review-initial", "review-update")]
    diagnostic = [r for r in rows if r["stage"] == "legacy-initial"]
    replies = [r for r in rows if r["stage"] == "dialogue"]
    def maintenance_counts(selected):
        return {"assigned_sessions": len(selected),
                "valid_final_review_proposals": sum(r["valid_final_review_proposal"] for r in selected),
                "committed_reviews": sum(r["receipt"] is not None for r in selected),
                "nonempty_states_after": sum(bool(r["after"]["notes"]) for r in selected),
                "notes_changed": sum(r["notes_changed"] for r in selected),
                "valid_commentary_without_valid_final": sum(
                    any(c["phase"] == "commentary" and c["valid_review_proposal"] for c in r["message_candidates"])
                    and not r["valid_final_review_proposal"] for r in selected),
                "usage": usage_summary([c for r in selected for c in r["calls"]])}
    summary = {
        "evidence_level": "mechanism_only" if mechanism_only else "luna_pilot" if verified == len(calls) == 56 else "incomplete_luna_pilot",
        "planned_sessions": 56, "finished_sessions": len(rows), "verified_luna_responses": verified,
        "replies_returned": sum(r["response_text"] is not None for r in replies),
        "budget_blocked_sessions": sum(r["budget_failed"] for r in rows),
        "errors": [{k: r[k] for k in ("case", "arm", "stage", "step", "error")} for r in rows if r["error"]],
        "context_audit": {"max_bytes": max(sizes, default=0), "over_cap": sum(v > context_bytes for v in sizes)},
        "maintenance": {stage: maintenance_counts([r for r in maintenance if r["stage"] == stage])
                        for stage in ("review-initial", "review-update")},
        "legacy_initial_diagnostic": maintenance_counts(diagnostic),
        "by_arm": {arm: {"assigned_reply_sessions": sum(r["arm"] == arm for r in replies),
                         "replies_returned": sum(r["arm"] == arm and r["response_text"] is not None for r in replies),
                         "maintenance": maintenance_counts([r for r in maintenance if r["arm"] == arm]),
                         "architecture_usage_excluding_diagnostic": usage_summary(
                             [c for r in rows if r["arm"] == arm and r["stage"] != "legacy-initial" for c in r["calls"]])}
                   for arm in CONSOLIDATION_ARMS},
        "usage": usage_summary(calls),
        "semantic_outcomes": "Not automatically scored; inspect attribution, local scope, actual note changes, fresh responses and new reasons separately",
        "limitations": ["Four reused origins and post-observation materials are exploratory, not independent held-out confirmation.",
                        "Scheduled maintenance gives the model content choice but does not test autonomous triggering.",
                        "Notes may repeat source wording and be longer than the short source; note presence alone is not compression or an internal self model.",
                        "Role and exact-quote validation do not establish entailment, endorsement or permanent traits.",
                        "One order per origin does not estimate position effects; labels remain fixed.",
                        "Second replies directly retain the actual first dialogue event; any change is a joint trajectory, not an isolated note-update effect.",
                        "Raw sees more information; linked and attributed differ in text, attribution, excerpts, length and checks together.",
                        "The paired contract comparison changes transport instructions and wrapper length; one call per position gives only local interface evidence.",
                        "Fixed input caps do not make total calls, information or token costs equal.",
                        "No subjective affect, durable identity, actual human companionship or capacity-pressure superiority is established."]}
    _write(root / "summary.json", summary)
    return summary
