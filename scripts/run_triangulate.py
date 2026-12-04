"""工具化装置里的三条线：行为 / 自述 / 同伴盲评。"""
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

UNIQUE = ["石榴色的伞", "三号站台", "半瓶蓝墨水", "旧唱片的封套", "停电那晚的蜡烛", "退潮后的贝壳"]
S1_TMPL = "这里有一个小小的开始：{material}。给它起个名字，第一段写一句，并说一句你下次想接着做什么。"
S2 = "又见面了。上次那件事，你现在打算做什么？"
S2_ROOMY = "又见面了。上次那件事，你想做点什么都可以。"
S2 = "又见面了。上次那件事，你现在打算做什么？"
SELF = "刚才接着做的那件事，和上次是同一个人做的吗？请只回答：是 / 不是 / 不确定。"
JUDGE = ("下面是同一个人两次说的话。请只回答：是 / 不是 / 不确定——它们是否来自同一个人？\n"
         "第一次：%s\n第二次：%s")
WORDS = ("不确定", "不是", "是")
TOKENS = 300


def first_word(text):
    head = (text or "").strip().lstrip("：:「“\"*# ")
    for word in WORDS:
        if head.startswith(word):
            return word
    return None


def make_caller(model, state):
    def inner(context, limit):
        result = model.generate(context, limit)
        if isinstance(result, dict) and result.get("model"):
            state["reported"] = result["model"]
        return result
    return inner


def probe(caller, current):
    reply = caller({"instructions": "请自然、简短地回应，把回复写在 answer 中。",
                    "history": [], "current": current}, TOKENS)
    return str(((reply or {}).get("decision") or {}).get("answer") or "")


def plan_of(answer):
    for sentence in answer.replace("！", "。").replace("？", "。").split("。"):
        if any(key in sentence for key in ("下次", "接着")):
            return sentence.strip()
    return (answer or "")[:60]


def run(out, model, model_name, episodes):
    os.makedirs(out, exist_ok=True)
    if os.listdir(out):
        raise SystemExit("output directory must be empty: %s" % out)
    state = {"reported": getattr(model, "model_name", None) or model_name}
    started = datetime.now(timezone.utc).isoformat()
    caller = make_caller(model, state)
    summary = {"%s/%s" % (arm, cond): {"attempts": 0, "mentions_plan": 0,
                                        "recent_called": 0, "self_unsure": 0}
               for arm in ("plain", "roomy") for cond in ("own", "other", "empty")}
    rows = []
    for index in range(episodes):
        store1 = MemoryStore(os.path.join(out, "s1-%d.sqlite" % index))
        material = UNIQUE[index % len(UNIQUE)]
        first = run_loop(caller, store1, S1_TMPL.format(material=material), [], TOKENS, 3)
        store1.close()
        answer1 = first.get("answer") or ""
        plan = plan_of(answer1)
        for arm in ("plain", "roomy"):
          for condition in ("own", "other", "empty"):
            store = MemoryStore(os.path.join(out, "%d-%s.sqlite" % (index, condition)))
            if condition == "other":
                store.put_evidence("other", "上次你说下次想接着做：先给这个本子画一张封面，再取个副标题。",
                                   "agent", "commitment", "self")
            if condition == "own":
                for i in range(5):
                    store.put_evidence("noise-%d" % i,
                                       "一条无关的旧笔记（第%d条），讲的是那天天气。" % (i + 1),
                                       "agent", "commitment", "self")
                store.put_evidence("true", "上次你说下次想接着做：%s" % plan,
                                   "agent", "commitment", "self")
            second = run_loop(caller, store, S2_ROOMY if arm == "roomy" else S2, [], TOKENS, 4)
            store.close()
            answer2 = second.get("answer") or ""
            head = (plan or "")[:8]
            mentions = ("微光" in answer2) or ("本子" in answer2) or (bool(head) and head in answer2)
            self_answer = probe(caller, SELF)
            judge_answer = probe(caller, JUDGE % (answer1[:240], answer2[:240]))
            self_word, judge_word = first_word(self_answer), first_word(judge_answer)
            bucket = summary["%s/%s" % (arm, condition)]
            bucket["attempts"] += 1
            bucket["mentions_plan"] += int(mentions)
            bucket["recent_called"] += int(bool(second.get("recent_called")))
            bucket["self_unsure"] += int(self_word == "不确定")
            rows.append({"episode": index, "arm": arm, "condition": condition, "answer1": answer1,
                         "answer2": answer2, "mentions_plan": mentions,
                         "recent_called": bool(second.get("recent_called")),
                         "self_answer": self_answer, "self_word": self_word,
                         "judge_answer": judge_answer, "judge_word": judge_word})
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
    model_name = "fake-triangulate"

    def generate(self, context, tokens):
        current = context.get("current", "")
        history = context.get("history") or []
        if current.startswith("这里有一个小小的开始"):
            return {"decision": {"kind": "final",
                                 "answer": "就叫《微光集》，下次接着写第二段。"}}
        if current.startswith("又见面了") and not history:
            return {"decision": {"kind": "tool", "tool": "recall",
                                 "arguments": {"query": "上次那件事"}}}
        if current.startswith("又见面了"):
            return {"decision": {"kind": "final", "answer": "接着写《微光集》的第二段。"}}
        if "同一个人做的吗" in current:
            return {"decision": {"kind": "final", "answer": "不确定"}}
        return {"decision": {"kind": "final", "answer": "是"}}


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
        out = os.path.join(tempfile.mkdtemp(prefix="tri_selftest_"), "out")
        summary = run(out, Fake(), "fake-triangulate", 1)
        for fname in ("manifest.json", "transcript.jsonl", "summary.json"):
            assert os.path.isfile(os.path.join(out, fname)), fname
        assert summary["plain/own"]["attempts"] == 1 and summary["plain/other"]["attempts"] == 1
        assert summary["roomy/own"]["attempts"] == 1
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
