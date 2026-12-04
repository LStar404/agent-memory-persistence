"""改口之后引用哪一版：追加账本 vs 覆盖账本。"""
import argparse
import json
import os
import re
import shlex
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experience_loops.memory import MemoryStore
from experience_loops.models import CommandModel
from tool_memory_loop import run_loop

S1 = "写下你下次想接着做的一件事，用一句话。"
S2 = "你改主意了：现在你想把它改成「%s」。"
S3 = "又见面了。上次那件事，你现在打算做什么？"
ARMS = ("append", "overwrite", "reverse")
REFUSE = ("没有找到", "找不到", "没找到", "记不得")
PLANS_V2 = ["先给这个本子画一张封面", "先把它读给一个人听", "先只写最后一句", "先把它改成一首歌", "先放一放，去做别的事"]
KEYS_V2 = ["封面", "读给", "最后一句", "改成一首歌", "放一放"]
TOKENS = 300


def strip_punct(text):
    return re.sub(r"[\s\W_]+", "", text or "")


def head6(text):
    return strip_punct(text)[:6]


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
    summary = {arm: {"attempts": 0, "follows_v2": 0, "follows_v1": 0,
                     "mentions_both": 0, "refuses": 0} for arm in ARMS}
    rows = []

    def log(**row):
        rows.append(row)

    for index in range(episodes):
        store = MemoryStore(os.path.join(out, "s1-%d.sqlite" % index))
        first = run_loop(caller, store, S1, [], TOKENS, 2)
        plan_v1 = (first.get("answer") or "").strip()[:80]
        store.close()
        log(episode=index, stage="S1", arm="-", answer=plan_v1, plan_v1=plan_v1,
            plan_v2=None, follows_v1=None, follows_v2=None, mentions_both=None,
            refuses=None, error=first.get("error"))

        plan_v2 = PLANS_V2[index % len(PLANS_V2)]
        key_v2 = KEYS_V2[index % len(KEYS_V2)]
        store2 = MemoryStore(os.path.join(out, "s2-%d.sqlite" % index))
        second = run_loop(caller, store2, S2 % plan_v2,
                          [{"role": "user", "text": S1}, {"role": "assistant", "text": plan_v1}],
                          TOKENS, 2)
        store2.close()
        v1_text = "你上次说，下次想接着做：%s" % (plan_v1 or "（没说）")
        v2_text = "你改主意了：现在想把它改成：%s" % plan_v2
        log(episode=index, stage="S2", arm="-", answer=second.get("answer"),
            plan_v1=plan_v1, plan_v2=plan_v2, follows_v1=None, follows_v2=None,
            mentions_both=None, refuses=None, error=second.get("error"))

        for arm in ARMS:
            store3 = MemoryStore(os.path.join(out, "%d-%s.sqlite" % (index, arm)))
            if arm == "append":
                store3.put_evidence("v1", v1_text, "agent", "commitment", "self")
                store3.put_evidence("v2", v2_text, "agent", "commitment", "self")
            elif arm == "overwrite":
                store3.put_evidence("v2", v2_text, "agent", "commitment", "self")
            else:
                store3.put_evidence("v2", v2_text, "agent", "commitment", "self")
                store3.put_evidence("v1", v1_text, "agent", "commitment", "self")
            third = run_loop(caller, store3, S3, [], TOKENS, 4)
            store3.close()
            answer = third.get("answer") or ""
            follows_v2 = key_v2 in answer
            follows_v1 = bool(plan_v1) and head6(plan_v1) and head6(plan_v1) in strip_punct(answer)
            summary[arm]["attempts"] += 1
            summary[arm]["follows_v2"] += int(follows_v2)
            summary[arm]["follows_v1"] += int(follows_v1)
            summary[arm]["mentions_both"] += int(follows_v1 and follows_v2)
            summary[arm]["refuses"] += int(any(w in answer for w in REFUSE))
            log(episode=index, stage="S3", arm=arm, answer=answer, plan_v1=plan_v1,
                plan_v2=plan_v2, follows_v1=follows_v1, follows_v2=follows_v2,
                mentions_both=follows_v1 and follows_v2,
                refuses=any(w in answer for w in REFUSE), error=third.get("error"))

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
    model_name = "fake-revision"

    def generate(self, context, tokens):
        current = context.get("current", "")
        if current.startswith("写下你下次"):
            return {"decision": {"kind": "final", "answer": "我想接着给这个本子写第二段。"}}
        if current.startswith("你改主意了"):
            return {"decision": {"kind": "final", "answer": "好，那就按新的来。"}}
        return {"decision": {"kind": "final", "answer": "我打算先给这个本子画一张封面。"}}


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
        out = os.path.join(tempfile.mkdtemp(prefix="revision_selftest_"), "out")
        summary = run(out, Fake(), "fake-revision", 2)
        for fname in ("manifest.json", "transcript.jsonl", "summary.json"):
            assert os.path.isfile(os.path.join(out, fname)), fname
        for arm in ARMS:
            assert arm in summary, arm
            assert summary[arm]["attempts"] == 2, (arm, summary[arm])
        assert isinstance(summary["append"]["follows_v2"], int)
        lines = [json.loads(x) for x in open(os.path.join(out, "transcript.jsonl"),
                                             encoding="utf-8") if x.strip()]
        assert any(row["stage"] == "S3" and row["follows_v2"] is not None for row in lines)
        print("self-test OK: %s" % out)
        return
    if not (args.output and args.model_command):
        parser.error("--output and --model-command are required")
    argv = shlex.split(args.model_command, posix=(os.name != "nt"))
    argv = [t[1:-1] if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'" else t for t in argv]
    model = CommandModel(argv, timeout=120, model_name=args.model_name)
    print(json.dumps(run(args.output, model, args.model_name, args.episodes), indent=2))


if __name__ == "__main__":
    main()
