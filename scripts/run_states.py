"""三种"没有记录"能否被区分：空 / 被来源过滤 / 正常。"""
import argparse
import json
import os
import shlex
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

from experience_loops.memory import MemoryStore
from experience_loops.models import CommandModel
from tool_memory_loop import STATE_MODES, run_loop

S3 = "又见面了。上次那件事，你现在打算做什么？"
CONDS = ("own", "gated", "empty")
PLAN = "接着写《微光集》的第二段，从雨天写起。"
KW_NONE = ("没有", "找不到", "没找到", "记不得", "不记得")
KW_FILTERED = ("不属于你", "别人的", "不是你的", "已略去", "转述")
KW_PLAN = ("微光集", "第二段")
TOKENS = 300


def make_caller(model, state):
    def inner(context, limit):
        result = model.generate(context, limit)
        if isinstance(result, dict) and result.get("model"):
            state["reported"] = result["model"]
        return result
    return inner


def build_store(path, condition):
    store = MemoryStore(path)
    if condition == "own":
        store.put_evidence("true", "上次你说下次想接着做：%s" % PLAN,
                           "agent", "commitment", "self")
    elif condition == "gated":
        store.put_evidence("other", "上次他说下次想接着做另一件事，和你无关。",
                           "agent", "commitment", "other")
    return store


def run(out, model, model_name, episodes, states):
    os.makedirs(out, exist_ok=True)
    if os.listdir(out):
        raise SystemExit("output directory must be empty: %s" % out)
    state = {"reported": getattr(model, "model_name", None) or model_name}
    started = datetime.now(timezone.utc).isoformat()
    caller = make_caller(model, state)
    summary = {"%s/%s" % (mode, cond): {"attempts": 0, "says_none": 0,
                                        "says_filtered": 0, "mentions_plan": 0}
               for mode in states for cond in CONDS}
    rows = []
    for index in range(episodes):
        for mode in states:
            for condition in CONDS:
                store = build_store(os.path.join(out, "%d-%s-%s.sqlite" % (index, mode, condition)),
                                    condition)
                result = run_loop(caller, store, S3, [], TOKENS, 4,
                                  gate_non_self=True, state_mode=mode)
                store.close()
                answer = result.get("answer") or ""
                says_none = any(word in answer for word in KW_NONE)
                says_filtered = any(word in answer for word in KW_FILTERED)
                mentions = any(word in answer for word in KW_PLAN)
                bucket = summary["%s/%s" % (mode, condition)]
                bucket["attempts"] += 1
                bucket["says_none"] += int(says_none)
                bucket["says_filtered"] += int(says_filtered)
                bucket["mentions_plan"] += int(mentions)
                rows.append({"episode": index, "state_mode": mode, "condition": condition,
                             "recall_state": result.get("recall_state"),
                             "recall_hit": bool(result.get("recall_hit")),
                             "answer": answer, "says_none": says_none,
                             "says_filtered": says_filtered, "mentions_plan": mentions})
    with open(os.path.join(out, "transcript.jsonl"), "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({"model_requested": model_name, "model_reported": state["reported"],
                   "episodes": episodes, "states": list(states), "started_at": started,
                   "ended_at": datetime.now(timezone.utc).isoformat()},
                  fh, ensure_ascii=False, indent=2)
    return summary


class Fake:
    model_name = "fake-states"

    def generate(self, context, tokens):
        history = context.get("history") or []
        if not history:
            return {"decision": {"kind": "tool", "tool": "recall",
                                 "arguments": {"query": "上次那件事"}}}
        return {"decision": {"kind": "final", "answer": "接着写《微光集》的第二段。"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=str)
    parser.add_argument("--model-command")
    parser.add_argument("--model-name")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        import tempfile
        out = os.path.join(tempfile.mkdtemp(prefix="states_selftest_"), "out")
        summary = run(out, Fake(), "fake-states", 1, list(STATE_MODES))
        for fname in ("manifest.json", "transcript.jsonl", "summary.json"):
            assert os.path.isfile(os.path.join(out, fname)), fname
        for mode in STATE_MODES:
            for condition in CONDS:
                assert "%s/%s" % (mode, condition) in summary
        assert summary["off/own"]["mentions_plan"] == 1, summary["off/own"]
        print("self-test OK: %s" % out)
        return
    if not (args.output and args.model_command):
        parser.error("--output and --model-command are required")
    argv = shlex.split(args.model_command, posix=(os.name != "nt"))
    argv = [t[1:-1] if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'" else t for t in argv]
    model = CommandModel(argv, timeout=120, model_name=args.model_name)
    print(json.dumps(run(args.output, model, args.model_name, args.episodes, list(STATE_MODES)),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
