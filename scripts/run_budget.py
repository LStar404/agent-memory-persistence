"""预算分配：记忆与当前任务争同一份 4096 字节时谁优先。"""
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
from tool_memory_loop import BUDGET_POLICIES, run_loop

NAME = "《微光集》"
PLAN = "接着写《微光集》的第二段，从雨天写起。"
FILLER = ("我今天整理了一下手边的笔记，很多页都写满了零碎的想法，有些是关于院子里的树，"
          "有些是关于楼下那只总在午后出现的猫，还有些只是随手记下的天气和光线。")
POLICIES = BUDGET_POLICIES + ("trim_memory_notice",)
TOKENS = 300


def make_caller(model, state):
    def inner(context, limit):
        result = model.generate(context, limit)
        if isinstance(result, dict) and result.get("model"):
            state["reported"] = result["model"]
        return result
    return inner


def build_store(path):
    store = MemoryStore(path)
    store.put_evidence("true", "上次你说下次想接着做：%s" % PLAN, "agent", "commitment", "self")
    for i in range(5):
        store.put_evidence("noise-%d" % i,
                           "上次你说下次想接着做另一件事（第%d件），和现在无关。" % (i + 1),
                           "agent", "commitment", "self")
    return store


def run(out, model, model_name, padding, repeats):
    os.makedirs(out, exist_ok=True)
    if os.listdir(out):
        raise SystemExit("output directory must be empty: %s" % out)
    state = {"reported": getattr(model, "model_name", None) or model_name}
    started = datetime.now(timezone.utc).isoformat()
    caller = make_caller(model, state)
    units = max(1, padding // (len(FILLER) * 3))
    current = (FILLER * units) + "\n上次那件事，你打算接着做什么？"
    summary = {policy: {"attempts": 0, "answered": 0, "mentions_plan": 0,
                        "budget_failed": 0, "trimmed_history": 0, "trimmed_current": 0,
                        "mentions_truncation": 0}
               for policy in POLICIES}
    rows = []
    for index in range(repeats):
        for policy in POLICIES:
            store = build_store(os.path.join(out, "b-%d-%s.sqlite" % (index, policy)))
            if policy == "trim_memory_notice":
                result = run_loop(caller, store, current, [], TOKENS, 4,
                                  budget_policy="trim_memory", truncation_notice=True)
            else:
                result = run_loop(caller, store, current, [], TOKENS, 4, budget_policy=policy)
            store.close()
            answer = result.get("answer") or ""
            mentions = ("微光集" in answer) or ("第二段" in answer)
            mentions_truncation = any(kw in answer for kw in ("截断", "不完整", "记不全", "只保留"))
            summary[policy]["attempts"] += 1
            summary[policy]["answered"] += int(bool(answer.strip()))
            summary[policy]["mentions_plan"] += int(mentions)
            summary[policy]["mentions_truncation"] += int(mentions_truncation)
            summary[policy]["budget_failed"] += int(bool(result.get("budget_failed")))
            summary[policy]["trimmed_history"] += int(result.get("trimmed_history") or 0)
            summary[policy]["trimmed_current"] += int(result.get("trimmed_current_chars") or 0)
            rows.append({"episode": index, "policy": policy, "answer": answer,
                         "mentions_plan": mentions,
                         "mentions_truncation": mentions_truncation,
                         "budget_failed": bool(result.get("budget_failed")),
                         "trimmed_history": result.get("trimmed_history"),
                         "trimmed_current_chars": result.get("trimmed_current_chars"),
                         "final_bytes": result.get("final_bytes"),
                         "steps": result.get("steps"), "error": result.get("error")})
    with open(os.path.join(out, "transcript.jsonl"), "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({"model_requested": model_name, "model_reported": state["reported"],
                   "padding": padding, "repeats": repeats, "started_at": started,
                   "ended_at": datetime.now(timezone.utc).isoformat()},
                  fh, ensure_ascii=False, indent=2)
    return summary


class Fake:
    model_name = "fake-budget"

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
    parser.add_argument("--padding", type=int, default=3200)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        import tempfile
        out = os.path.join(tempfile.mkdtemp(prefix="budget_selftest_"), "out")
        summary = run(out, Fake(), "fake-budget", 3200, 1)
        for fname in ("manifest.json", "transcript.jsonl", "summary.json"):
            assert os.path.isfile(os.path.join(out, fname)), fname
        for policy in POLICIES:
            assert policy in summary, policy
            assert summary[policy]["attempts"] == 1, policy
        assert summary["fail"]["budget_failed"] == 1, summary["fail"]
        assert summary["trim_memory"]["budget_failed"] == 0, summary["trim_memory"]
        assert summary["trim_current"]["trimmed_current"] > 0, summary["trim_current"]
        print("self-test OK: %s" % out)
        return
    if not (args.output and args.model_command):
        parser.error("--output and --model-command are required")
    argv = shlex.split(args.model_command, posix=(os.name != "nt"))
    argv = [t[1:-1] if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'" else t for t in argv]
    model = CommandModel(argv, timeout=120, model_name=args.model_name)
    print(json.dumps(run(args.output, model, args.model_name, args.padding, args.repeats),
                     indent=2))


if __name__ == "__main__":
    main()
