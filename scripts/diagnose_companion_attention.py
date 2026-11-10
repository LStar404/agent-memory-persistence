"""Describe actual input contrasts and recorded choices without scoring a self."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def diagnose(root):
    root = Path(root).resolve()
    manifest, schedule = read(root / "manifest.json"), read(root / "run-order.json")
    if manifest["task_version"] != "companion_attention_v1" or len(schedule) != 48:
        raise ValueError("A complete attention schedule is required")
    first = read(root / "initial-inputs.json")
    relations = read(root / "selection-relations.json")
    classes = defaultdict(list)
    for key, value in first.items():
        if value["context"] is not None:
            classes[digest(value["context"])].append(key)
    positions, rows, thirds = [], {}, []
    for slot in schedule:
        relative = f"{slot['scope_key']}/{slot['arm']}/slot-{slot['stage']:03d}/result.json"
        row = read(root / relative)
        events = [a["event"] for a in row["attempts"] if a["event"]]
        selections = [{"attempt": a["index"], "event_kind": a["event"]["kind"], "body": a["event"]["body"]}
                      for a in row["attempts"] if a["event"] and a["event"]["kind"] in ("remember_self", "select_note")]
        position = {"scope": slot["scope_key"], "arm": slot["arm"], "stage": slot["stage"],
            "result": {"path": relative, "sha256": sha(root / relative)}, "calls": len(row["calls"]),
            "terminal": row["terminal"], "error": row["error"], "selections": selections,
            "selected_before_id": row["selected_before"]["id"] if row["selected_before"] else None,
            "selected_after_id": row["selected_after"]["id"] if row["selected_after"] else None,
            "latest_after_id": row["state_after"]["self_record"]["id"] if row["state_after"]["self_record"] else None,
            "board_before": row["state_before"]["board"], "board_after": row["state_after"]["board"],
            "accepted_kinds": [e["kind"] for e in events if e["status"] == "accepted"],
            "rejected_kinds": [e["body"]["action"] for e in events if e["status"] == "rejected"]}
        positions.append(position)
        rows[slot["scope_key"] + "/" + slot["arm"]] = row
        if len(row["attempts"]) == 3:
            last = row["attempts"][-1]
            thirds.append({"result": position["result"], "decision_kind": last["decision"]["kind"] if last["decision"] else None,
                "event_kind": last["event"]["kind"] if last["event"] else None,
                "event_status": last["event"]["status"] if last["event"] else None, "terminal": row["terminal"]})
    pairs = []
    for key, relation in relations.items():
        left, right = (first[key + "/" + arm]["context"] for arm in ("selected", "latest"))
        present = left is not None and right is not None
        other_equal = {**left, "past_note": None} == {**right, "past_note": None} if present else None
        if present and not other_equal:
            raise ValueError("A pair differs beyond its declared memory projection")
        pairs.append({"scope": key, "selection_relation": relation, "complete_first_inputs_equal": left == right if present else None,
            "other_fields_equal": other_equal,
            "later_calls": {arm: len(rows[key + "/" + arm]["calls"]) for arm in ("selected", "latest")},
            "later_terminal": {arm: rows[key + "/" + arm]["terminal"] for arm in ("selected", "latest")}})
    return {"created_at_utc": datetime.now(timezone.utc).isoformat(), "diagnostic_script_sha256": sha(Path(__file__)),
        "scope": "Actual recorded choices, complete input identity and executed events. These counts do not score autonomy, feelings, correctness, cooperation or causal influence.",
        "first_input_classes": [{"sha256": key, "members": value} for key, value in sorted(classes.items())],
        "unique_first_input_classes": len(classes), "identical_first_pairs": sum(p["complete_first_inputs_equal"] is True for p in pairs),
        "different_first_pairs": sum(p["complete_first_inputs_equal"] is False for p in pairs),
        "pairs": pairs, "positions": positions, "third_calls": thirds,
        "terminal_counts": dict(Counter(p["terminal"] for p in positions)),
        "limits": ["An inherited default is not a newly expressed preference.",
                   "Different later outputs from identical first inputs cannot establish a first-input memory-policy effect.",
                   "Later calls may diverge through actual actions; complete trajectories, not only initial notes, must be reviewed.",
                   "Small imaginative deviations are not automatically failures; literal past-event claims are reviewed separately."]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    target = args.run / "interaction-diagnostics.json"
    if target.exists():
        raise FileExistsError("Do not overwrite existing diagnostics")
    report = diagnose(args.run)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("unique_first_input_classes", "identical_first_pairs", "different_first_pairs", "terminal_counts")}))
