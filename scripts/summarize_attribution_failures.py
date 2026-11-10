"""Preserve interface failures and absent interventions without changing outcomes."""

from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(root):
    rows = [read(p) for p in sorted(root.glob("*/*/*/result.json"))]
    reviews = [r for r in rows if r["stage"] in ("initial", "correction")]
    failures, kinds, interventions, comparisons = [], Counter(), [], []
    for row in reviews:
        if row["receipt"]:
            kind = "explicit_keep" if row["receipt"]["operation"] == "keep" else (
                "changed_existing_notes" if row["before"]["notes"] and row["before"]["notes"] != row["after"]["notes"]
                else "first_nonempty_write" if not row["before"]["notes"] and row["after"]["notes"]
                else "replace_no_content_change")
        else:
            kind = "no_committed_review"
        kinds[(row["stage"], kind)] += 1
        interventions.append({"case": row["case"], "format": row["format"], "stage": row["stage"],
                              "kind": kind, "before_revision": row["before"]["revision"],
                              "after_revision": row["after"]["revision"]})
        if not row["error"]:
            continue
        call = row["calls"][0] if row["calls"] else {}
        payload = call.get("response") or call.get("error", {})
        metadata = payload.get("metadata", {})
        raw = metadata.get("raw_output_text")
        raw_object = None
        if raw is not None:
            if hashlib.sha256(raw.encode("utf-8")).hexdigest() != metadata.get("raw_output_sha256"):
                raise ValueError("A preserved failure output hash does not match")
            try:
                raw_object = json.loads(raw)
            except ValueError:
                pass
        decision = row["decision"]
        if (isinstance(raw_object, dict) and raw_object.get("kind") == "final"
                and raw_object.get("answer") == "" and raw_object.get("arguments_json") == "{}"):
            category = "empty_final_answer"
        elif decision and decision["kind"] == "final":
            category = "conversation_instead_of_review_action"
        elif decision and decision["kind"] == "tool":
            category = "invalid_review_arguments"
        else:
            category = "other_or_unavailable_output"
        failures.append({"case": row["case"], "format": row["format"], "stage": row["stage"],
                         "category": category, "error": row["error"], "decision": decision,
                         "raw_output_text": raw, "raw_output_sha256": metadata.get("raw_output_sha256"),
                         "usage": payload.get("usage"),
                         "note": "Observed final output only; no reconstruction of reasoning or intent"})
    for case in sorted({r["case"] for r in rows}):
        for fmt in ("linked", "attributed"):
            pair = {r["stage"]: r for r in rows if r["case"] == case and r["format"] == fmt
                    and r["stage"] in ("frozen", "updated")}
            left, right = pair["frozen"], pair["updated"]
            comparisons.append({"case": case, "format": fmt,
                                "same_state": left["state"] == right["state"],
                                "same_actual_context": bool(left["calls"] and right["calls"]
                                    and left["calls"][0]["context"] == right["calls"][0]["context"]),
                                "same_reply": left["response_text"] == right["response_text"]})
    result = {"review_slots": len(reviews), "failure_count": len(failures),
              "failure_categories": dict(Counter(f["category"] for f in failures)),
              "failure_details": failures, "intervention_details": interventions,
              "intervention_counts": {stage: {kind: n for (s, kind), n in kinds.items() if s == stage}
                                      for stage in ("initial", "correction")},
              "paired_probes": comparisons,
              "limits": ["No result was repaired, replaced, regraded or rerun.",
                         "Empty final messages explain a parser rejection but not why the model returned them.",
                         "First writes are not revisions of earlier valid notes; identical inputs are absent interventions.",
                         "The preserved visible text is not a trace of private reasoning."]}
    (root / "interface-diagnostics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    report = summarize(args.run)
    print(json.dumps({key: report[key] for key in ("review_slots", "failure_count", "failure_categories", "intervention_counts")}, indent=2))
