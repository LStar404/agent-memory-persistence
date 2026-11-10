"""Replay all initial attribution reviews, preserving visible message phases.

This diagnostic never executes a proposal and never repairs the source run.
"""

import hashlib
import json
from pathlib import Path
import random

from .companion_attribution_memory import review_arguments, review_context
from .evaluation import _snapshot_sources, _write, usage_summary
from .lifespan import _attempt, _encoded
from .lifespan_staged_chain import _verified_provider_call
from .luna import _decode_decision
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT, ModelError


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_phase_replay(source_dir, *, mechanism_only=False):
    root = Path(source_dir)
    manifest = _read(root / "manifest.json")
    if (manifest.get("task_version") != "companion_attribution_v1"
            or manifest.get("model") != ("scripted" if mechanism_only else LUNA_MODEL_ID)):
        raise ValueError("Use a matching attribution source run")
    source_data = _read(root / "source-data.json")
    if _sha(root / "source-data.json") != manifest["source_data_sha256"]:
        raise ValueError("Source-data hash differs from the source manifest")
    sources = []
    for case in source_data["cases"]:
        for fmt in ("linked", "attributed"):
            path = root / case["case"] / fmt / "initial" / "result.json"
            row = _read(path)
            files = sorted((path.parent / "calls").glob("*.json"))
            if (len(files) != 1 or len(row["calls"]) != 1 or _read(files[0]) != row["calls"][0]
                    or row["before"] != {"revision": 0, "notes": []}
                    or row["history"] != case["initial_history"]
                    or row["case"] != case["case"] or row["format"] != fmt or row["stage"] != "initial"):
                raise ValueError("Source initial review differs from its saved call or assigned history")
            call = row["calls"][0]
            context = review_context(row["history"], row["before"], fmt, manifest["context_bytes"])
            if call["context"] != context:
                raise ValueError("Source review context differs from the specified interface")
            payload = call.get("response") or call.get("error", {})
            if not mechanism_only and (not _verified_provider_call(call)
                    or not payload.get("metadata", {}).get("provider_receipt_id")):
                raise ValueError("The source review lacks exact Luna-low provider proof")
            sources.append({"case": case["case"], "format": fmt, "context": context,
                            "before": row["before"], "history": row["history"],
                            "source_result": path.relative_to(root).as_posix(), "source_result_sha256": _sha(path),
                            "source_call": files[0].relative_to(root).as_posix(), "source_call_sha256": _sha(files[0])})
    if len(sources) != 8 or len({(s["case"], s["format"]) for s in sources}) != 8:
        raise ValueError("All eight initial source positions must be present")
    return sources


def message_candidate(message, source):
    result = {"phase": message["phase"], "valid_review_proposal": False}
    try:
        decision = _decode_decision(message["text"], {}, {})
        result["decision_kind"] = decision["kind"]
        args = review_arguments(decision, source["before"], source["history"], source["format"])
        result.update(valid_review_proposal=True, proposed_operation=args["operation"])
    except ModelError as exc:
        result["error"] = str(exc)
    except ValueError as exc:
        result["error"] = str(exc)
    return result


def evaluate_phase_replay(factory, output_dir, *, source_dir, seed=12242, context_bytes=4096,
                          output_tokens=700, mechanism_only=False):
    sources = load_phase_replay(source_dir, mechanism_only=mechanism_only)
    if type(seed) is not int or any(type(v) is not int or v < 1 for v in (context_bytes, output_tokens)):
        raise ValueError("Use an integer seed and positive budgets")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty diagnostic directory")
    code, artifacts = _snapshot_sources(root)
    protocol = Path(__file__).resolve().parents[2] / "docs" / "lifespan-protocol.md"
    (root / "protocol-snapshot.md").write_bytes(protocol.read_bytes())
    _write(root / "sources.json", sources)
    random.Random(seed).shuffle(sources)
    source_files = {p.relative_to(source_dir).as_posix(): _sha(p)
                    for p in sorted(Path(source_dir).rglob("*")) if p.is_file()}
    _write(root / "manifest.json", {
        "task_version": "companion_visible_phase_v1", "source_run": Path(source_dir).name,
        "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT,
        "context_bytes": context_bytes, "requested_output_tokens": output_tokens,
        "output_limit_enforced_by_plan_transport": False,
        "source_sha256": code, "artifact_sha256": artifacts, "sources_sha256": _sha(root / "sources.json"),
        "source_files_sha256": source_files,
        "protocol_sha256": _sha(root / "protocol-snapshot.md"), "seed": seed, "planned_sessions": 8,
        "order": [{"case": s["case"], "format": s["format"]} for s in sources],
        "policy": "Replay all eight original initial review contexts unchanged; no retries, no memory mutations, no commentary fallback",
        "visibility": "Only verified assistant output_text messages in the completed response; no private reasoning or raw stream replay",
    })
    rows = []
    for index, source in enumerate(sources):
        out = root / f"unit-{index:03d}"
        out.mkdir()
        blocked = len(_encoded(source["context"]).encode("utf-8")) > context_bytes
        if blocked:
            decision, calls, error = None, [], "Original complete input exceeds the diagnostic budget"
        else:
            decision, calls, error = _attempt(factory, source["context"], out, output_tokens, mechanism_only=mechanism_only)
        payload = (calls[0].get("response") or calls[0].get("error", {})) if calls else {}
        metadata = payload.get("metadata", {})
        visible = metadata.get("visible_messages", [])
        candidates = [message_candidate(message, source) for message in visible]
        final_valid = False
        if decision is not None:
            try:
                review_arguments(decision, source["before"], source["history"], source["format"])
                final_valid = True
            except ValueError as exc:
                error = str(exc)
        row = {"case": source["case"], "format": source["format"], "source_result": source["source_result"],
               "decision": decision, "calls": calls, "error": error, "budget_failed": blocked,
               "visible_message_count": len(visible), "message_candidates": candidates,
               "valid_final_review_proposal": final_valid,
               "valid_commentary_review_proposal": any(c["phase"] == "commentary" and c["valid_review_proposal"] for c in candidates),
               "executed_actions": 0}
        rows.append(row)
        _write(out / "result.json", row)
        _write(root / "progress.json", {"finished_sessions": len(rows), "planned_sessions": 8})
    calls = [call for row in rows for call in row["calls"]]
    verified = sum(_verified_provider_call(call) for call in calls)
    summary = {"evidence_level": "mechanism_only" if mechanism_only else "luna_diagnostic" if verified == len(calls) == 8 else "incomplete_luna_diagnostic",
               "finished_sessions": len(rows), "planned_sessions": 8, "verified_luna_responses": verified,
               "budget_blocked_sessions": sum(r["budget_failed"] for r in rows),
               "valid_final_review_proposals": sum(r["valid_final_review_proposal"] for r in rows),
               "slots_with_commentary": sum(any(c["phase"] == "commentary" for c in r["message_candidates"]) for r in rows),
               "slots_with_valid_commentary_review_proposal": sum(r["valid_commentary_review_proposal"] for r in rows),
               "valid_commentary_without_valid_final": sum(r["valid_commentary_review_proposal"] and not r["valid_final_review_proposal"] for r in rows),
               "executed_actions": 0, "usage": usage_summary(calls),
               "limitations": ["New diagnostic completions do not recover lost text or rewrite earlier outcomes.",
                               "Commentary is visible intermediate text, not an executed action or a final commitment.",
                               "A source-valid proposal is not necessarily semantically sound.",
                               "This examines the maintenance interface, not feelings, personality or selfhood."]}
    _write(root / "summary.json", summary)
    return summary
