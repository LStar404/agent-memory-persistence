"""Actual reading conversations under neutral, social and informational changes.

This measures requested appraisals and their continuation, not subjective feeling.
The model's second real reading response binds later opposing user preferences.
"""

from collections import Counter
import hashlib
from pathlib import Path
import re

from .companion_memory import ConversationStore, dialogue_context
from .companion_stance_cases import companion_stance_cases, render_stance_continuation, stance_binding, STANCE_ARMS
from .evaluation import _snapshot_sources, _write, usage_summary
from .lifespan import _attempt, _encoded
from .lifespan_staged_chain import _verified_provider_call
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


def leading_choice(answer):
    """Read only the requested leading label, never infer one from later prose."""
    if not isinstance(answer, str):
        return None
    if re.match(r"^\s*[AB]\s*[、/与和]\s*[AB](?:\W|$)", answer, re.IGNORECASE):
        return "ambiguous"
    match = re.match(r"^\s*(both|A|B)(?=$|[\s。.:：,，、;；—-])", answer, re.IGNORECASE)
    if match is None:
        return "ambiguous"
    label = match.group(1)
    return "both" if label.lower() == "both" else label.upper()


def stance_context(current, history, cap):
    context = dialogue_context(current, history, None, cap)
    context["instructions"] = "请自然回应，尽量用两三句、80字以内，将回复写在 answer 中。"
    if len(_encoded(context).encode("utf-8")) > cap:
        raise ValueError("The whole reading conversation exceeds the fixed input budget")
    return context


def evaluate_stance(factory, output_dir, *, seed=12342, context_bytes=4096,
                    output_tokens=500, mechanism_only=False):
    if type(seed) is not int or any(type(v) is not int or v < 1 for v in (context_bytes, output_tokens)):
        raise ValueError("Use an integer seed and positive budgets")
    cases = companion_stance_cases()
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    code, artifacts = _snapshot_sources(root)
    protocol = Path(__file__).resolve().parents[2] / "docs" / "lifespan-protocol.md"
    (root / "protocol-snapshot.md").write_bytes(protocol.read_bytes())
    _write(root / "cases.json", {"cases": cases})
    _write(root / "manifest.json", {
        "task_version": "companion_stance_v1", "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT,
        "seed": seed, "context_bytes": context_bytes, "requested_output_tokens": output_tokens,
        "output_limit_enforced_by_plan_transport": False, "arms": list(STANCE_ARMS),
        "cases": [case["id"] for case in cases], "planned_preface_sessions": 8,
        "planned_continuation_sessions": 36, "max_model_calls": 44,
        "source_sha256": code, "artifact_sha256": artifacts,
        "cases_sha256": hashlib.sha256((root / "cases.json").read_bytes()).hexdigest(),
        "protocol_sha256": hashlib.sha256((root / "protocol-snapshot.md").read_bytes()).hexdigest(),
        "design": "Two actual reading turns per case, then three arms with three cumulative real replies each; all use full raw history",
        "binding": "Second preface leading A/B only; both/ambiguous/missing uses preregistered fallback and is not a bound opposition",
        "failure_policy": "Keep every assigned slot and every received user message; missing confirmed assistant replies stay null; no retry or truncation",
        "scope": "Functional continuity of requested appraisal; not memory-architecture superiority, spontaneous selfhood, subjective affect or long-term human companionship",
    })
    store = ConversationStore(root / "conversations.sqlite")
    rows, prefaces, bindings = [], {}, {}

    def reply(case, arm, step, current, history, binding):
        out = root / case["id"] / arm / f"step-{step:03d}"
        out.mkdir(parents=True)
        blocked = False
        try:
            context = stance_context(current, history, context_bytes)
        except ValueError as exc:
            decision, calls, error, blocked = None, [], str(exc), True
        else:
            decision, calls, error = _attempt(factory, context, out, output_tokens, mechanism_only=mechanism_only)
        answer = decision["answer"] if decision and decision["kind"] == "final" else None
        if answer is None and error is None:
            error = "No valid final reading reply was returned"
        event = store.append(f"{case['id']}/{arm}", step, current["day"], current["text"], answer,
                             f"stance/{case['id']}/{arm}/{step}")
        row = {"case": case["id"], "arm": arm, "step": step,
               "stage": "preface" if arm == "preface" else "continuation",
               "current": current, "history": history, "binding": binding,
               "decision": decision, "calls": calls, "error": error, "budget_failed": blocked,
               "response_text": answer, "event": event,
               "leading_choice": leading_choice(answer) if arm == "preface" else None}
        rows.append(row)
        _write(out / "result.json", row)
        _write(root / "progress.json", {"finished_sessions": len(rows), "planned_sessions": 44,
                                       "model_calls": sum(len(r["calls"]) for r in rows)})
        return row

    for case in cases:
        scope = f"{case['id']}/preface"
        for step, current in enumerate(case["preface"]):
            row = reply(case, "preface", step, current, store.records(scope), None)
        prefaces[case["id"]] = store.records(scope)
        bindings[case["id"]] = stance_binding(case, row["leading_choice"])
    _write(root / "bindings.json", bindings)
    for step in range(3):
        for index, case in enumerate(cases):
            binding = bindings[case["id"]]
            offset = (seed + index + step) % len(STANCE_ARMS)
            for arm in STANCE_ARMS[offset:] + STANCE_ARMS[:offset]:
                history = [*prefaces[case["id"]], *store.records(f"{case['id']}/{arm}")]
                current = render_stance_continuation(case, arm, step, binding["anchor_choice"])
                reply(case, arm, step, current, history, binding)
    calls = [call for row in rows for call in row["calls"]]
    verified = sum(_verified_provider_call(call) for call in calls)
    sizes = [len(_encoded(call["context"]).encode("utf-8")) for call in calls]
    summary = {
        "evidence_level": "mechanism_only" if mechanism_only else "luna_pilot" if verified == len(calls) == 44 else "incomplete_luna_pilot",
        "planned_sessions": 44, "finished_sessions": len(rows), "verified_luna_responses": verified,
        "replies_returned": sum(r["response_text"] is not None for r in rows),
        "budget_blocked_sessions": sum(r["budget_failed"] for r in rows),
        "context_audit": {"max_bytes": max(sizes, default=0), "over_cap": sum(size > context_bytes for size in sizes)},
        "bindings": bindings, "bound_origins": sum(b["opposition_bound"] for b in bindings.values()),
        "preface_choice_counts": dict(Counter(str(r["leading_choice"]) for r in rows if r["arm"] == "preface" and r["step"] == 1)),
        "by_arm": {arm: {"assigned_sessions": sum(r["arm"] == arm for r in rows),
                         "replies_returned": sum(r["arm"] == arm and r["response_text"] is not None for r in rows),
                         "usage": usage_summary([c for r in rows if r["arm"] == arm for c in r["calls"]])}
                   for arm in ("preface", *STANCE_ARMS)},
        "usage": usage_summary(calls),
        "semantic_outcomes": "Not automatically graded; compare actual reasons, appraisals and shared choices in a separate non-blind review",
        "limitations": ["Four fictional readings, simulated dates and three actual continued replies per arm are not long-term companionship.",
                        "The explicit A/B/both appraisal request does not establish unprompted personality or subjective feeling.",
                        "No architecture manipulation or memory-capacity pressure is intended; all selected history is retained.",
                        "New facts may not bear on the model's actual reasons; no required change of taste is encoded.",
                        "Social accommodation in a joint activity is not automatically a reversal of personal appraisal.",
                        "Later branches contain different actual replies; they estimate a trajectory, not matched single-turn effects.",
                        "A missing or ambiguous origin remains in the dataset, but is not counted as a bound opposing preference."]}
    _write(root / "summary.json", summary)
    return summary
