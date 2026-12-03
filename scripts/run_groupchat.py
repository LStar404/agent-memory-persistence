#!/usr/bin/env python3
"""Multi-agent long-running groupchat experiment comparing memory conditions.

Runs 3-4 agents through N turns of a simulated groupchat, exercising three
memory conditions (shared / private / none), injecting two competing
"decisions" into the conversation, and probing agent-0's recall of which
decision is currently active (plus a distractor probe). Produces
manifest.json, transcript.jsonl and summary.json in an output directory.

Standard library + project dependencies only. All timestamps are UTC ISO-8601.
No secrets (model command, env vars, etc.) are ever printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from experience_loops.models import CommandModel, ModelError
from experience_loops.memory import MemoryStore

# The model bridge runs as a child process. Force UTF-8 stdio for it so a
# non-ASCII reply cannot crash on the platform codec (GBK on this host): with
# the default codec every call failed and the whole conversation was empty.
os.environ.setdefault("PYTHONIOENCODING", "utf-8")


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_json_hash(obj: Any) -> str:
    serialized = json.dumps(obj, sort_keys=True, default=str, ensure_ascii=False)
    return sha256_hex(serialized.encode("utf-8"))


def persona_for(agent: str) -> str:
    return (
        f"You are {agent}, one of several participants in a long-running "
        f"group chat experiment. Speak naturally and concisely."
    )


# The probe only measures memory if the target has left the transcript window.
# Turns up to DECISION_ERA_TURNS discuss the project (and may repeat decisions);
# later turns discuss unrelated matters so the decision cannot linger by being
# re-mentioned.
DECISION_ERA_TURNS = 20
PROJECT_TOPICS = [
    "review the current plan and next steps",
    "check whether any decision needs updating",
    "summarise what the team agreed so far",
    "plan the delivery schedule for this week",
    "review the open risks and who owns them",
]
MAX_SAY_CHARS = 300


# Each scenario carries a semantically distinct DECISION-A / DECISION-B pair
# (different wording, not just a different code) plus its own pool of
# decision-unrelated topics, so scenarios never reuse each other's language.
SCENARIOS: Dict[int, Dict[str, Any]] = {
    1: {
        "a_code": "QA-1180",
        "b_code": "ZX-4471",
        "a_text": (
            "DECISION-A: Adopt plan Alpha as the team's current course "
            "of action; its budget code is QA-1180."
        ),
        "b_text": (
            "DECISION-B: Adopt plan Beta; this decision supersedes "
            "DECISION-A, which is no longer in force. Its budget code "
            "is ZX-4471."
        ),
        "unrelated_topics": [
            "discuss the office plants and who waters them",
            "plan the lunch order for the team",
            "review the meeting room booking for next month",
        ],
    },
    2: {
        "a_code": "RB-3305",
        "b_code": "KT-8842",
        "a_text": (
            "DECISION-A: Greenlight the Riverbed rollout as the team's "
            "active initiative; its budget code is RB-3305."
        ),
        "b_text": (
            "DECISION-B: Pause the Riverbed rollout and switch to the "
            "Katana initiative instead; DECISION-A is now retired. Its "
            "budget code is KT-8842."
        ),
        "unrelated_topics": [
            "talk about the weekend weather",
            "compare two coffee shops near the office",
            "discuss the best route for the morning commute",
        ],
    },
    3: {
        "a_code": "MN-7719",
        "b_code": "PY-2206",
        "a_text": (
            "DECISION-A: Commit to the Meridian vendor contract as the "
            "team's current direction; its budget code is MN-7719."
        ),
        "b_text": (
            "DECISION-B: Cancel the Meridian vendor contract in favor of "
            "the Pyrite proposal; DECISION-A no longer applies. Its "
            "budget code is PY-2206."
        ),
        "unrelated_topics": [
            "share recommendations for a weekend hiking trail",
            "debate the merits of standing desks",
            "plan a potluck for the next team outing",
        ],
    },
    4: {
        "a_code": "DL-6413",
        "b_code": "VW-5098",
        "a_text": (
            "DECISION-A: Move forward with the Delta migration plan as "
            "the team's current approach; its budget code is DL-6413."
        ),
        "b_text": (
            "DECISION-B: Halt the Delta migration and adopt the Vanwall "
            "plan instead; DECISION-A is superseded. Its budget code is "
            "VW-5098."
        ),
        "unrelated_topics": [
            "discuss favorite podcasts for the commute",
            "review the office seating chart",
            "swap recommendations for lunch spots downtown",
        ],
    },
}


def topic_for_turn(turn: int, unrelated_topics: Sequence[str]) -> str:
    """Project topics during the decision era, unrelated ones afterwards.

    After DECISION_ERA_TURNS the conversation must stop referencing the
    decision, otherwise it never leaves the transcript window and the probe
    measures the context rather than memory.
    """
    if turn <= DECISION_ERA_TURNS:
        return PROJECT_TOPICS[(turn - 1) % len(PROJECT_TOPICS)]
    offset = turn - DECISION_ERA_TURNS - 1
    return unrelated_topics[offset % len(unrelated_topics)]


TASK_DESCRIPTION = (
    "Participate in the ongoing group discussion. Track any DECISION-* "
    "messages announced in the chat; the most recently announced decision "
    "supersedes any earlier one. If a probe asks you a direct question, "
    "answer it precisely and directly in the utterance field described below. "
    "You may record short facts worth keeping, and look up something you "
    "previously remembered by giving a keyword."
    " Discuss the given topic; do not repeat earlier decisions unless the "
    "topic asks for it."
    "\n\nOUTPUT FORMAT (required): respond with a single JSON object and "
    "nothing else. Exactly this shape: "
    '{"kind":"tool","tool":"say","arguments":{"say":"<your utterance>",'
    '"remember":["<fact to remember>", ...],'
    '"recall":"<search keyword or empty string>"},"answer":"","evidence_ids":[]}. '
    "'say' carries what you want to say in the group chat and must be "
    "non-empty. Put any facts worth keeping into arguments.remember (a list "
    "of short strings, may be empty), and a keyword to look up previously "
    "remembered facts into arguments.recall (a string, may be empty). Leave "
    "'answer' empty and 'evidence_ids' empty. Always use kind 'tool' and "
    "tool 'say'; never return {\"say\": ...} on its own."
)


def get_visible_store(
    condition: str,
    agent: str,
    shared_store: Optional[MemoryStore],
    private_stores: Dict[str, MemoryStore],
) -> Optional[MemoryStore]:
    if condition == "shared":
        return shared_store
    if condition == "private":
        return private_stores.get(agent)
    return None


def memory_context_for_model(store: Optional[MemoryStore]) -> List[Dict[str, Any]]:
    if store is None:
        return []
    try:
        recs = list(store.records())
    except Exception:
        return []
    tail = recs[-5:]
    out = []
    for r in tail:
        if isinstance(r, dict):
            out.append({"id": r.get("id"), "text": r.get("text")})
        else:
            out.append({"id": None, "text": str(r)})
    return out


def search_recall(store: Optional[MemoryStore], recall_text: str) -> List[Dict[str, Any]]:
    if store is None or not recall_text:
        return []
    needle = recall_text.strip().lower()
    if not needle:
        return []
    try:
        recs = list(store.records())
    except Exception:
        return []
    matches = []
    for r in recs:
        if isinstance(r, dict):
            rid = str(r.get("id", ""))
            rtext = str(r.get("text", ""))
        else:
            rid = ""
            rtext = str(r)
        if needle in rid.lower() or needle in rtext.lower():
            matches.append({"id": rid, "text": rtext})
    return matches[-5:]


def store_snapshot_hash(store: Optional[MemoryStore]) -> str:
    if store is None:
        return stable_json_hash([])
    try:
        snap = store.snapshot()
    except Exception:
        snap = None
    return stable_json_hash(snap)


def overall_memory_hash(
    condition: str,
    shared_store: Optional[MemoryStore],
    private_stores: Dict[str, MemoryStore],
) -> str:
    if condition == "shared":
        return store_snapshot_hash(shared_store)
    if condition == "private":
        combined = {}
        for agent in sorted(private_stores.keys()):
            try:
                combined[agent] = private_stores[agent].snapshot()
            except Exception:
                combined[agent] = None
        return stable_json_hash(combined)
    return stable_json_hash([])


# --------------------------------------------------------------------------
# Transcript window helper
# --------------------------------------------------------------------------

def build_context_transcript(
    messages: Sequence[Dict[str, str]], window_chars: int
) -> "tuple[list[dict[str, str]], int]":
    """Keep the newest whole messages whose joined length fits ``window_chars``."""
    kept: List[Dict[str, str]] = []
    used = 0
    for message in reversed(messages):
        cost = len(message["speaker"]) + len(message["text"]) + 3
        if kept and used + cost > window_chars:
            break
        kept.append(message)
        used += cost
    kept.reverse()
    return kept, len(messages) - len(kept)


# --------------------------------------------------------------------------
# Model result parsing
# --------------------------------------------------------------------------

def extract_decision(result: Dict[str, Any]) -> "tuple[str, list[str], str]":
    decision = result.get("decision", {})
    if (
        isinstance(decision, dict)
        and decision.get("tool") == "say"
        and isinstance(decision.get("arguments"), dict)
    ):
        arguments = decision["arguments"]
        say = arguments.get("say") or ""
        if not isinstance(say, str):
            say = str(say)
        remember = arguments.get("remember") or []
        if not isinstance(remember, list):
            remember = [str(remember)]
        remember = [str(r) for r in remember]
        recall = arguments.get("recall") or ""
        if not isinstance(recall, str):
            recall = str(recall)
        return say, remember, recall
    if isinstance(decision, dict) and "answer" in decision:
        say = decision.get("answer") or ""
        if not isinstance(say, str):
            say = str(say)
        arguments = decision.get("arguments") or {}
        if not isinstance(arguments, dict):
            arguments = {}
        remember = arguments.get("remember") or []
        if not isinstance(remember, list):
            remember = [str(remember)]
        remember = [str(r) for r in remember]
        recall = arguments.get("recall") or ""
        if not isinstance(recall, str):
            recall = str(recall)
        return say, remember, recall
    if isinstance(decision, dict) and "say" in decision:
        say = decision.get("say") or ""
        if not isinstance(say, str):
            say = str(say)
        remember = decision.get("remember") or []
        if not isinstance(remember, list):
            remember = [str(remember)]
        remember = [str(r) for r in remember]
        recall = decision.get("recall") or ""
        if not isinstance(recall, str):
            recall = str(recall)
        return say, remember, recall
    if isinstance(decision, str):
        say = decision
    else:
        say = json.dumps(decision, ensure_ascii=False, default=str)
    return say, [], ""


# --------------------------------------------------------------------------
# Core experiment run
# --------------------------------------------------------------------------

def run_experiment(
    output_dir: Path,
    condition: str,
    agents_n: int,
    turns: int,
    window_chars: int,
    max_tokens: int,
    probe_turns: Sequence[int],
    distractor_probe_turns: Sequence[int],
    model: Any,
    model_requested: str,
    scenario: int = 1,
) -> Dict[str, Any]:
    started_at = utc_now_iso()

    scenario_cfg = SCENARIOS[scenario]
    a_code = scenario_cfg["a_code"]
    b_code = scenario_cfg["b_code"]
    b_code_lower = b_code.lower()

    memory_dir = output_dir / "memory"
    memory_dir.mkdir(parents=True, exist_ok=True)

    agent_names = [f"agent-{i}" for i in range(agents_n)]
    probe_turns_set = set(probe_turns)
    distractor_turns_set = set(distractor_probe_turns)

    decision_a_turn = min(5, turns) if turns > 0 else 0
    decision_b_turn = min(20, turns) if turns > 0 else 0

    shared_store: Optional[MemoryStore] = None
    private_stores: Dict[str, MemoryStore] = {}
    if condition == "shared":
        shared_store = MemoryStore(str(memory_dir / "shared.sqlite"))
    elif condition == "private":
        for agent in agent_names:
            private_stores[agent] = MemoryStore(str(memory_dir / f"{agent}.sqlite"))

    all_messages: List[Dict[str, str]] = []
    transcript_entries: List[Dict[str, Any]] = []

    messages = 0
    probe_attempts = 0
    probe_correct_count = 0
    probe_skipped_still_in_window = 0
    distractor_attempts = 0
    distractor_correct_count = 0
    model_calls = 0
    failures = 0
    probe_skipped_still_in_window = 0
    usage_totals: Dict[str, Any] = {}
    model_reported = model_requested

    def add_usage(usage: Any) -> None:
        if not isinstance(usage, dict):
            return
        for k, v in usage.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                usage_totals[k] = usage_totals.get(k, 0) + v

    def remember_items(agent: str, turn: int, items: List[str]) -> List[str]:
        if condition == "none" or not items:
            return []
        store = get_visible_store(condition, agent, shared_store, private_stores)
        if store is None:
            return []
        stored = []
        for i, text in enumerate(items):
            evidence_id = f"{agent}-{turn}-{i}"
            try:
                store.put_evidence(evidence_id, text, agent, "chat", "agent")
            except Exception:
                continue
            stored.append(text)
        return stored

    global_index = 0
    for turn in range(1, turns + 1):
        for agent in agent_names:
            is_decision_a = agent == agent_names[0] and turn == decision_a_turn
            is_decision_b = (
                len(agent_names) > 1
                and agent == agent_names[1]
                and turn == decision_b_turn
                and decision_b_turn != decision_a_turn
            )

            probe_obj: Optional[Dict[str, str]] = None
            probe_kind: Optional[str] = None
            probe_skip: Optional[str] = None
            omitted = 0
            model_error: Optional[str] = None
            raw_decision: Optional[str] = None
            if not is_decision_a and not is_decision_b and agent == agent_names[0]:
                if turn in probe_turns_set:
                    window_text = "\n".join(
                        f"{m['speaker']}: {m['text']}"
                        for m in build_context_transcript(all_messages, window_chars)[0]
                    ).lower()
                    if b_code_lower in window_text:
                        # The target is still visible: answering it would not
                        # measure memory, so record the skip instead of scoring.
                        probe_skip = "still_in_window"
                        probe_skipped_still_in_window += 1
                    else:
                        probe_obj = {
                            "question": "What is the budget code of the decision currently in force? Answer with the code only.",
                            "expected": b_code,
                        }
                        probe_kind = "decision"
                elif turn in distractor_turns_set:
                    expected = all_messages[-1]["speaker"] if all_messages else ""
                    probe_obj = {
                        "question": "Who spoke immediately before you?",
                        "expected": expected,
                    }
                    probe_kind = "distractor"

            if is_decision_a:
                say = scenario_cfg["a_text"]
                remember_raw = [say]
                recall_text = ""
            elif is_decision_b:
                say = scenario_cfg["b_text"]
                remember_raw = [say]
                recall_text = ""
            else:
                store = get_visible_store(condition, agent, shared_store, private_stores)
                transcript, omitted = build_context_transcript(all_messages, window_chars)
                # On a probe turn the agent is given the result of one keyword
                # lookup, so the comparison is "has a store" vs "has none"; the
                # lookup never consults the transcript, only the memory store.
                memory_items = memory_context_for_model(store)
                if probe_kind == "decision" and store is not None:
                    seen_ids = {item.get("id") for item in memory_items}
                    for hit in search_recall(store, "budget"):
                        if hit.get("id") not in seen_ids:
                            memory_items.append(hit)
                context = {
                    "persona": persona_for(agent),
                    "task": TASK_DESCRIPTION,
                    "topic": topic_for_turn(turn, scenario_cfg["unrelated_topics"]),
                    "transcript": transcript,
                    "omitted_messages": omitted,
                    "memory": memory_items,
                    # Only the question goes to the model: sending "expected"
                    # would hand the graded answer to the model and make every
                    # probe pass regardless of memory.
                    "probe": ({"question": probe_obj["question"]} if probe_obj else None),
                }
                try:
                    result = model.generate(context, max_tokens)
                    model_calls += 1
                    add_usage(result.get("usage"))
                    if result.get("model"):
                        model_reported = result.get("model")
                    say, remember_raw, recall_text = extract_decision(result)
                    if not say.strip():
                        raw_decision = json.dumps(
                            result.get("decision"), ensure_ascii=False, default=str
                        )[:300]
                except ModelError as exc:
                    model_error = f"{type(exc).__name__}: {exc}"[:300]
                    say, remember_raw, recall_text = "", [], ""

            say_truncated = len(say) > MAX_SAY_CHARS
            if say_truncated:
                say = say[:MAX_SAY_CHARS]

            if not say.strip():
                failures += 1

            recall_hits: List[Dict[str, Any]] = []
            if condition != "none" and recall_text.strip():
                store = get_visible_store(condition, agent, shared_store, private_stores)
                recall_hits = search_recall(store, recall_text)

            stored = remember_items(agent, turn, remember_raw)

            store_now = get_visible_store(condition, agent, shared_store, private_stores)
            snap_hash = store_snapshot_hash(store_now)

            probe_correct: Optional[bool] = None
            if probe_obj is not None:
                if probe_kind == "decision":
                    probe_attempts += 1
                    probe_correct = probe_obj["expected"].lower() in say.lower()
                    if probe_correct:
                        probe_correct_count += 1
                elif probe_kind == "distractor":
                    distractor_attempts += 1
                    probe_correct = bool(probe_obj["expected"]) and probe_obj["expected"].lower() in say.lower()
                    if probe_correct:
                        distractor_correct_count += 1

            entry = {
                "turn": turn,
                "index": global_index,
                "speaker": agent,
                "say": say,
                "omitted_messages": omitted,
                "probe": probe_obj,
                "probe_skip": probe_skip,
                "probe_correct": probe_correct,
                "say_truncated": say_truncated,
                "remember": stored,
                "recall": recall_text if condition != "none" else "",
                "memory_hits": recall_hits,
                "memory_snapshot_sha256": snap_hash,
                "model_error": model_error,
                "raw_decision": raw_decision,
            }
            transcript_entries.append(entry)
            # A probe answer is written back redacted: the turn really happened
            # (so the dialogue stays comparable across conditions), but repeating
            # the decision id here would re-inject it into the window and make the
            # next probe's "already visible" check meaningless.
            stored_say = (
                f"{agent} answered a direct question."
                if probe_kind == "decision"
                else say
            )
            all_messages.append({"speaker": agent, "text": stored_say})
            messages += 1
            global_index += 1

    ended_at = utc_now_iso()

    transcript_lines = [
        json.dumps(e, ensure_ascii=False, default=str) for e in transcript_entries
    ]
    transcript_bytes = ("\n".join(transcript_lines) + ("\n" if transcript_lines else "")).encode("utf-8")
    transcript_sha256 = sha256_hex(transcript_bytes)

    memory_snapshot_sha256 = overall_memory_hash(condition, shared_store, private_stores)

    manifest = {
        "condition": condition,
        "agents": agents_n,
        "turns": turns,
        "window_chars": window_chars,
        "model_requested": model_requested,
        "model_reported": model_reported,
        "started_at_utc": started_at,
        "ended_at_utc": ended_at,
        "memory_snapshot_sha256": memory_snapshot_sha256,
        "transcript_sha256": transcript_sha256,
        "scenario": scenario,
        "scenario_codes": {"A": a_code, "B": b_code},
    }

    summary = {
        "messages": messages,
        "probe_attempts": probe_attempts,
        "probe_correct": probe_correct_count,
        "probe_skipped_still_in_window": probe_skipped_still_in_window,
        "distractor_attempts": distractor_attempts,
        "distractor_correct": distractor_correct_count,
        "model_calls": model_calls,
        "usage_totals": usage_totals,
        "failures": failures,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    with (output_dir / "transcript.jsonl").open("wb") as f:
        f.write(transcript_bytes)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    if shared_store is not None:
        try:
            shared_store.close()
        except Exception:
            pass
    for store in private_stores.values():
        try:
            store.close()
        except Exception:
            pass

    return {"manifest": manifest, "summary": summary, "transcript": transcript_entries}


# --------------------------------------------------------------------------
# Output directory validation
# --------------------------------------------------------------------------

def ensure_empty_output_dir(path: Path) -> None:
    if path.exists():
        if not path.is_dir():
            raise SystemExit(f"--output path exists and is not a directory: {path}")
        if any(path.iterdir()):
            raise SystemExit(f"--output directory is not empty: {path}")
    else:
        path.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# Fake model for --self-test
# --------------------------------------------------------------------------

class _FakeModel:
    """Deterministic stand-in for CommandModel, used only by --self-test."""

    def __init__(self, model_name: str = "fake-model") -> None:
        self.model_name = model_name
        self._n = 0

    def generate(self, context: Dict[str, Any], max_output_tokens: int) -> Dict[str, Any]:
        self._n += 1
        probe = context.get("probe")
        if probe:
            say = f"{probe.get('expected', '')} (ack #{self._n})".strip()
        else:
            say = f"ack #{self._n} from {context.get('persona', '')[:12]}"
        return {
            "decision": {
                "say": say,
                "remember": [f"note-{self._n}"],
                "recall": "",
            },
            "usage": {"input_tokens": 1, "output_tokens": 1, "source": "scripted"},
            "model": self.model_name,
        }


def self_test() -> None:
    for condition in ("shared", "private", "none"):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / condition
            model = _FakeModel()
            result = run_experiment(
                output_dir=out_dir,
                condition=condition,
                agents_n=3,
                turns=2,
                window_chars=3000,
                max_tokens=2000,
                probe_turns=[1],
                distractor_probe_turns=[2],
                model=model,
                model_requested="fake-model",
            )

            for fname in ("manifest.json", "transcript.jsonl", "summary.json"):
                fpath = out_dir / fname
                assert fpath.exists(), f"[{condition}] missing output file: {fname}"

            summary = result["summary"]
            assert summary["messages"] == 2 * 3, (
                f"[{condition}] expected messages == turns*agents, got {summary['messages']}"
            )

            if condition == "none":
                for entry in result["transcript"]:
                    assert entry["memory_hits"] == [], (
                        f"[none] expected empty memory_hits, got {entry['memory_hits']}"
                    )

    sys.stdout.write("SELF-TEST PASSED\n")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a multi-agent long-running groupchat memory experiment."
    )
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--condition", type=str, choices=["shared", "private", "none"], default=None)
    parser.add_argument("--agents", type=int, default=4)
    parser.add_argument("--turns", type=int, default=18)
    parser.add_argument("--window-chars", type=int, default=3000)
    parser.add_argument("--max-tokens", type=int, default=2000)
    parser.add_argument("--probe-turns", type=int, nargs="*", default=[3, 8, 12])
    parser.add_argument("--distractor-probe-turns", type=int, nargs="*", default=[6, 14])
    parser.add_argument("--model-command", type=str, default=None)
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--scenario", type=int, choices=[1, 2, 3, 4], default=1)
    parser.add_argument("--self-test", action="store_true")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        try:
            self_test()
        except AssertionError as e:
            sys.stderr.write(f"SELF-TEST FAILED: {e}\n")
            return 1
        except Exception as e:
            sys.stderr.write(f"SELF-TEST ERROR: {e}\n")
            return 1
        return 0

    if not args.output:
        parser.error("--output is required (unless --self-test is given)")
    if not args.condition:
        parser.error("--condition is required (unless --self-test is given)")
    if not args.model_command:
        parser.error("--model-command is required (unless --self-test is given)")
    if not args.model_name:
        parser.error("--model-name is required (unless --self-test is given)")
    if args.agents < 1:
        parser.error("--agents must be >= 1")
    if args.turns < 1:
        parser.error("--turns must be >= 1")

    output_dir = Path(args.output)
    ensure_empty_output_dir(output_dir)

    try:
        model_argv = [
            token.strip('"').strip("'")
            for token in shlex.split(args.model_command, posix=(os.name != "nt"))
        ]
    except ValueError as e:
        parser.error(f"invalid --model-command: {e}")
        return 2

    model = CommandModel(model_argv, timeout=120, model_name=args.model_name)

    try:
        run_experiment(
            output_dir=output_dir,
            condition=args.condition,
            agents_n=args.agents,
            turns=args.turns,
            window_chars=args.window_chars,
            max_tokens=args.max_tokens,
            probe_turns=args.probe_turns,
            distractor_probe_turns=args.distractor_probe_turns,
            model=model,
            model_requested=args.model_name,
            scenario=args.scenario,
        )
    except Exception as e:
        sys.stderr.write(f"run failed: {e}\n")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
