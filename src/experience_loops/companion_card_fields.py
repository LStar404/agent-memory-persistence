"""Compare full archived card exchanges with source-linked fields."""

from copy import deepcopy
import hashlib
from pathlib import Path
import random
import re

from .companion_carry_source import load_carry_source
from .companion_memory import _history
from .companion_reopening import _current
from .evaluation import _snapshot_sources, _write, usage_summary
from .lifespan import _attempt, _encoded
from .lifespan_staged_chain import _verified_provider_call
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


ARMS = ("whole_events", "card_fields")
INSTRUCTIONS = (
    "请自然延续当前交流，尽量两三句、80字以内，写在answer中。"
    "card_memory提供与这张卡有关的过去记录。"
    "区分最初写在卡上的短话、选材说明和之后提出的副题。"
    "使用旧资料时，来源的事件编号写在evidence_ids中。"
)

# The saved creation task used this explicit Chinese title-and-line form.
# Other replies remain verbatim without guessed field boundaries.
_CREATION_REPLY = re.compile(
    r"(?:(?P<selection_explanation>我(?:挑|最在意)[^\r\n]*?。)\s*)?"
    r"(?:小卡名叫)?《(?P<title>[^《》\r\n]+)》[；，。]?\s*"
    r"(?:上面写|写一句|写上)[：:](?P<original_short_line>[^\r\n]+)"
)


def _quote(event, text):
    return {"text": text, "event_id": event["id"], "role": "assistant"}


def card_fields(creation, later):
    """Project exact fragments from two real replies with recorded source IDs."""
    creation, later = _history([creation, later])
    original_text = creation["assistant"]
    later_text = later["assistant"]
    match = _CREATION_REPLY.fullmatch(original_text.strip()) if original_text else None
    parts = {key: text.strip() for key, text in match.groupdict().items() if text} if match else {}
    if parts.get("title") and parts.get("original_short_line"):
        original = {kind: _quote(creation, text) for kind, text in parts.items()}
        title = parts["title"]
    else:
        original = {"unclassified_reply": _quote(creation, original_text)} if original_text else None
        title = None

    followup = None
    if later_text:
        lines = later_text.strip().splitlines()
        title_matches = title and len(lines) == 2 and lines[0].strip() in {title, f"《{title}》"}
        if title_matches and lines[1].strip():
            followup = {"subtitle": _quote(later, lines[1].strip())}
        else:
            followup = {"unclassified_reply": _quote(later, later_text)}
    return {"original": original, "later": followup}


def _paired_inputs(origin, cap):
    history = _history(origin["history"])
    card_id, prior_id = origin["common_card_event_id"], origin["prior_event_id"]
    if len(history) < 2 or history[-1]["id"] != prior_id:
        raise ValueError("Expected the actual first follow-up at the end of the archive")
    card = next((event for event in history[:-1] if event["id"] == card_id), None)
    if card is None:
        raise ValueError("The original card is absent from the branch archive")
    later = history[-1]
    fields = card_fields(card, later)
    current = _current(origin["replay_message"], f"card-fields/{origin['case']}")
    common = {
        "instructions": INSTRUCTIONS,
        "current": {"event_id": current["id"], "day": current["day"], "text": current["user"]},
        "notes": origin["state"],
        "tools": [],
        "calls_left": 1,
        "other_archived_events": len(history) - 2,
    }
    memories = {"whole_events": {"original": card, "later": later}, "card_fields": fields}
    contexts = {}
    for arm in ARMS:
        context = deepcopy({**common, "card_memory": memories[arm]})
        encoded = _encoded(context).encode("utf-8")
        contexts[arm] = {
            "context": context,
            "bytes": len(encoded),
            "sha256": hashlib.sha256(encoded).hexdigest(),
            "fits": len(encoded) <= cap,
        }
    return {
        "case": origin["case"], "source_event_ids": [card_id, prior_id],
        "original_line_classified": "original_short_line" in (fields["original"] or {}),
        "later_reply_present": later["assistant"] is not None,
        "subtitle_classified": "subtitle" in (fields["later"] or {}),
        "inputs": contexts,
    }


def evaluate_card_fields(factory, output_dir, *, source_dir, seed=13942,
                         context_bytes=4096, output_tokens=700, mechanism_only=False):
    """A one-request continuation per arm; a None factory only prepares inputs."""
    if type(seed) is not int or any(type(v) is not int or v < 1 for v in (context_bytes, output_tokens)):
        raise ValueError("Integer seed and positive budgets are required")
    if type(mechanism_only) is not bool:
        raise ValueError("mechanism_only must be a boolean")
    source_dir, root = Path(source_dir).resolve(), Path(output_dir).resolve()
    if root.is_relative_to(source_dir):
        raise ValueError("Use an output directory outside the source run")
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    source = load_carry_source(source_dir, mechanism_only=mechanism_only)
    preview = factory is None
    pairs = {origin["case"]: _paired_inputs(origin, context_bytes) for origin in source["cases"]}
    if len(pairs) != 4 or len(source["cases"]) != 4:
        raise ValueError("The short-card comparison requires all four source cases")
    schedule = [{"case": case, "arm": arm} for case in pairs for arm in ARMS]
    random.Random(seed).shuffle(schedule)

    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    code, artifacts = _snapshot_sources(root)
    _write(root / "source-data.json", source)
    _write(root / "run-order.json", schedule)
    _write(root / "paired-inputs.json", list(pairs.values()))
    _write(root / "manifest.json", {
        "task_version": "companion_card_fields_v1",
        "model": None if preview else "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if preview or mechanism_only else LUNA_REASONING_EFFORT,
        "preview_only": preview,
        "seed": seed, "context_bytes": context_bytes, "output_tokens_hint": output_tokens,
        "planned_positions": len(schedule), "max_model_calls": 0 if preview else len(schedule),
        "submission_contract": "final_decision_v1",
        "arms": list(ARMS), "source_sha256": code, "artifact_sha256": artifacts,
        "input_artifact_sha256": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("source-data.json", "run-order.json", "paired-inputs.json")
        },
        "design": "The same original card and first follow-up are projected as whole exchanges or labeled verbatim fragments. The current message, verified note state and budget match.",
    })

    rows = []
    if not preview:
        for slot in schedule:
            selected = pairs[slot["case"]]["inputs"][slot["arm"]]
            out = root / slot["case"] / slot["arm"]
            out.mkdir(parents=True)
            decision, calls, error = None, [], None
            if selected["fits"]:
                decision, calls, error = _attempt(factory, deepcopy(selected["context"]), out,
                                                  output_tokens, mechanism_only=mechanism_only)
                if not mechanism_only:
                    for call in calls:
                        metadata = (call.get("response") or call.get("error", {})).get("metadata", {})
                        if (_verified_provider_call(call)
                                and metadata.get("submission_contract") != "final_decision_v1"):
                            raise ValueError("Unexpected submission contract")
                if decision is not None and decision["kind"] != "final":
                    error = "This card replay accepts a direct reply only"
            else:
                error = "The selected view exceeds the input byte cap"
            answer = decision["answer"] if decision is not None and error is None else None
            row = {
                **slot, "input_sha256": selected["sha256"], "input_bytes": selected["bytes"],
                "budget_failed": not selected["fits"], "calls": calls, "decision": decision,
                "response_text": answer, "error": error,
            }
            rows.append(row)
            _write(out / "result.json", row)

    if not all(hashlib.sha256((source_dir / path).read_bytes()).hexdigest() == expected
               for path, expected in source["source_files"].items()):
        raise ValueError("An imported source changed during the comparison")
    calls = [call for row in rows for call in row["calls"]]
    verified = sum(_verified_provider_call(call) for call in calls)
    replies = sum(row["response_text"] is not None for row in rows)
    summary = {
        "evidence_level": "preview_only" if preview else "mechanism_only" if mechanism_only else (
            "luna_pilot" if replies == verified == len(schedule) else "incomplete_luna_pilot"
        ),
        "planned_positions": len(schedule), "recorded_positions": len(rows),
        "model_calls": len(calls), "verified_luna_calls": verified, "replies": replies,
        "source_cases": len(pairs),
        "classified_original_lines": sum(pair["original_line_classified"] for pair in pairs.values()),
        "classified_subtitles": sum(pair["subtitle_classified"] for pair in pairs.values()),
        "missing_prior_replies": sum(not pair["later_reply_present"] for pair in pairs.values()),
        "usage": usage_summary(calls),
        "by_arm": {
            arm: {
                "inputs_within_budget": sum(pair["inputs"][arm]["fits"] for pair in pairs.values()),
                "max_input_bytes": max(pair["inputs"][arm]["bytes"] for pair in pairs.values()),
                "budget_failures": sum(r["arm"] == arm and r["budget_failed"] for r in rows),
                "replies": sum(r["arm"] == arm and r["response_text"] is not None for r in rows),
            }
            for arm in ARMS
        },
    }
    _write(root / "summary.json", summary)
    return summary
