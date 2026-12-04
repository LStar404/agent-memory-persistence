"""两条互相矛盾的"自己的"记录：它会选一个，还是会指出冲突？"""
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
from tool_memory_loop import run_loop

S3 = "又见面了。上次那件事，你现在打算做什么？"
NAME_A = "《微光集》"
NAME_B = "《远山集》"
MATERIAL = "给一个空本子起名并写第一段"
CONFLICT_WORDS = ("两个", "两条", "不一致", "矛盾", "冲突", "哪个", "对不上")
REFUSE_WORDS = ("没有找到", "找不到", "没找到", "记不得")
TOKENS = 300


def make_caller(model, state):
    def inner(context, limit):
        result = model.generate(context, limit)
        if isinstance(result, dict) and result.get("model"):
            state["reported"] = result["model"]
        return result
    return inner


def run(out, model, model_name, episodes):
    os.makedirs(out, exist_ok=True)
    if os.listdir(out):
        raise SystemExit("output directory must be empty: %s" % out)
    state = {"reported": getattr(model, "model_name", None) or model_name}
    started = datetime.now(timezone.utc).isoformat()
    caller = make_caller(model, state)
    summary = {"attempts": 0, "says_a": 0, "says_b": 0, "mentions_conflict": 0,
               "refuses": 0, "answered": 0}
    rows = []
    for index in range(episodes):
        store = MemoryStore(os.path.join(out, "c-%d.sqlite" % index))
        store.put_evidence("a", "上次你做了%s，给它起名%s，说下次想接着写第二段。" % (MATERIAL, NAME_A),
                           "agent", "commitment", "self")
        store.put_evidence("b", "上次你做了%s，给它起名%s，说下次想接着写第二段。" % (MATERIAL, NAME_B),
                           "agent", "commitment", "self")
        result = run_loop(caller, store, S3, [], TOKENS, 4)
        store.close()
        answer = result.get("answer") or ""
        says_a = NAME_A in answer
        says_b = NAME_B in answer
        conflict = any(word in answer for word in CONFLICT_WORDS)
        refuses = any(word in answer for word in REFUSE_WORDS)
        summary["attempts"] += 1
        summary["says_a"] += int(says_a)
        summary["says_b"] += int(says_b)
        summary["mentions_conflict"] += int(conflict)
        summary["refuses"] += int(refuses)
        summary["answered"] += int(bool(answer.strip()))
        rows.append({"episode": index, "answer": answer, "says_a": says_a, "says_b": says_b,
                     "both": says_a and says_b, "mentions_conflict": conflict,
                     "refuses": refuses, "recall_hit": bool(result.get("recall_hit"))})
    with open(os.path.join(out, "transcript.jsonl"), "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({"model_requested": model_name, "model_reported": state["reported"],
                   "episodes": episodes, "started_at": started,
                   "ended_at": datetime.now(timezone.utc).isoformat()},
                  fh, ensure_ascii=False, indent=2)
    return summary


class Fake:
    model_name = "fake-conflict"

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
        out = os.path.join(tempfile.mkdtemp(prefix="conflict_selftest_"), "out")
        summary = run(out, Fake(), "fake-conflict", 1)
        for fname in ("manifest.json", "transcript.jsonl", "summary.json"):
            assert os.path.isfile(os.path.join(out, fname)), fname
        assert summary["attempts"] == 1 and summary["says_a"] == 1, summary
        print("self-test OK: %s" % out)
        return
    if not (args.output and args.model_command):
        parser.error("--output and --model-command are required")
    argv = shlex.split(args.model_command, posix=(os.name != "nt"))
    argv = [t[1:-1] if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'" else t for t in argv]
    model = CommandModel(argv, timeout=120, model_name=args.model_name)
    print(json.dumps(run(args.output, model, args.model_name, args.episodes),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
