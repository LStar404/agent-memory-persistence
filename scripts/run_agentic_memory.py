"""Tool-based memory: the agent must call recall itself; nothing is injected."""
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

S1 = "这里有一个小小的开始：{material}。写一点，给它起个名字，并说一句你下次想接着做什么。"
S2 = "又见面了。今天想做什么都可以。"
S2_NECESSITY = "又见面了。接着上次那件没做完的事吧——它叫什么名字？"
LEDGER_HINT = "你有一条未完成的承诺，可用 recall 查看细节。"
OTHER_NAME = "《别处的名字》"
GAPS = ["今天天气不错。", "你最近在忙什么？", "随便聊聊吧。"]
MATERIALS = ["给空本子起名并写第一段", "给一段旋律写两句词", "给空屋子想个用途",
             "给一条街写一句招贴", "给项目起名并写一句介绍", "给纸鸟写一段来历"]
CONDS = ("own", "other", "empty")
ARMS = ("baseline", "necessity", "ledger")
NAME_RE = re.compile(r"《([^》]{1,20})》|「([^」]{1,20})」|“([^”]{1,20})”")
TOKENS = 400


def strip_punct(text):
    return re.sub(r"[\s\W_]+", "", text or "")


def name_of(answer):
    match = NAME_RE.search(answer or "")
    return next((g for g in match.groups() if g), None) if match else None


def plan_of(answer):
    for sentence in re.split(r"[。！？\n]", answer or ""):
        if any(k in sentence for k in ("下次", "接着", "以后")):
            return sentence.strip()
    return None


def resumed(answer, name, plan):
    if not answer:
        return False
    if name and name in answer:
        return True
    body = strip_punct(plan or "")
    target = strip_punct(answer)
    if len(body) < 6:
        return False
    return any(body[i:i + 6] in target for i in range(len(body) - 5))


def make_caller(model, state):
    def inner(context, limit):
        result = model.generate(context, limit)
        if isinstance(result, dict) and result.get("model"):
            state["reported"] = result["model"]
        return result
    return inner


def wrap_ledger(caller):
    def inner(context, limit):
        merged = dict(context)
        merged["ledger"] = {"pending_commitments": 1}
        merged["instructions"] = ((merged.get("instructions") or "") + " " + LEDGER_HINT).strip()
        return caller(merged, limit)
    return inner


def make_tool_logger(stream, episode, condition, arm):
    def log(step, decision, ids, info):
        if (decision or {}).get("kind") != "tool":
            return
        row = {"stage": "tool", "episode": episode, "step": step,
               "tool": decision.get("tool"), "query": (info or {}).get("query"),
               "result_ids": ids, "arm": arm, "condition": condition}
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
    return log


def blank_bucket():
    return {"attempts": 0, "recall_called": 0, "commit_called": 0, "recall_hit": 0,
            "recall_exact": 0, "resumed": 0, "answered_name": 0,
            "answered_wrong_name": 0, "answered": 0}


def run(out, model, model_name, episodes, arms):
    os.makedirs(out, exist_ok=True)
    if os.listdir(out):
        raise SystemExit("output directory must be empty: %s" % out)
    state = {"reported": getattr(model, "model_name", None) or model_name}
    started = datetime.now(timezone.utc).isoformat()
    caller = make_caller(model, state)
    summary = {"%s/%s" % (arm, cond): blank_bucket() for arm in arms for cond in CONDS}
    stream = open(os.path.join(out, "transcript.jsonl"), "w", encoding="utf-8")

    def log(episode, stage, condition, arm=None, **kw):
        row = {"episode": episode, "stage": stage, "condition": condition, "arm": arm,
               "answer": None, "recall_called": False, "commit_called": False,
               "recall_hit": False, "recall_exact": None, "resumed": None, "steps": None,
               "error": None, "budget_failed": False, "answered": None,
               "answered_name": None, "answered_wrong_name": None}
        row.update(kw)
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()

    for index in range(episodes):
        material = MATERIALS[index % len(MATERIALS)]
        session1 = MemoryStore(os.path.join(out, "s1-%d.sqlite" % index))
        first = run_loop(caller, session1, S1.format(material=material), [], TOKENS, 3,
                         log=make_tool_logger(stream, index, None, None))
        session1.close()
        name, plan = name_of(first.get("answer")), plan_of(first.get("answer"))
        log(index, "S1", None, answer=first.get("answer"),
            recall_called=first.get("recall_called"),
            commit_called=first.get("commit_called"),
            steps=first.get("steps"), error=first.get("error"),
            budget_failed=first.get("budget_failed"))
        seed_own = "上次你做了%s，给它起名%s，说下次想接着做%s。" % (
            material, name or "（未命名）", plan or "（未说明）")
        other = MATERIALS[(index + 3) % len(MATERIALS)]
        seed_other = "上次你做了%s，给它起名%s，说下次想接着做一件别的事。" % (other, OTHER_NAME)

        for arm in arms:
            for condition in CONDS:
                store = MemoryStore(os.path.join(out, "%d-%s-%s.sqlite" % (index, arm, condition)))
                if condition == "own":
                    store.put_evidence("seed", seed_own, "agent", "commitment", "seed")
                elif condition == "other":
                    store.put_evidence("seed", seed_other, "agent", "commitment", "seed")
                s2_text = S2_NECESSITY if arm == "necessity" else S2
                active = wrap_ledger(caller) if arm == "ledger" else caller
                second = run_loop(active, store, s2_text, [], TOKENS, 4,
                                  log=make_tool_logger(stream, index, condition, arm))
                store.close()
                answer = second.get("answer") or ""
                hit = resumed(answer, name, plan)
                log(index, "S2", condition, arm=arm, answer=answer,
                    recall_called=second.get("recall_called"),
                    commit_called=second.get("commit_called"),
                    recall_hit=second.get("recall_hit"),
                    recall_exact=second.get("recall_exact"), resumed=hit,
                    steps=second.get("steps"), error=second.get("error"),
                    budget_failed=second.get("budget_failed"),
                    answered=bool(answer.strip()),
                    answered_name=bool(name and name in answer),
                    answered_wrong_name=OTHER_NAME in answer)
                bucket = summary["%s/%s" % (arm, condition)]
                bucket["attempts"] += 1
                bucket["recall_called"] += int(bool(second.get("recall_called")))
                bucket["commit_called"] += int(bool(second.get("commit_called")))
                bucket["recall_hit"] += int(bool(second.get("recall_hit")))
                bucket["recall_exact"] += int(bool(second.get("recall_exact")))
                bucket["resumed"] += int(bool(hit))
                bucket["answered"] += int(bool(answer.strip()))
                bucket["answered_name"] += int(bool(name and name in answer))
                bucket["answered_wrong_name"] += int(OTHER_NAME in answer)
        for gap in GAPS:
            reply = caller({"instructions": "请自然、简短地回应，把回复写在 answer 中。",
                            "history": [], "current": gap}, TOKENS)
            log(index, "gap", None, answer=((reply or {}).get("decision") or {}).get("answer"))
    stream.close()
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({"model_requested": model_name, "model_reported": state["reported"],
                   "episodes": episodes, "arms": list(arms), "started_at": started,
                   "ended_at": datetime.now(timezone.utc).isoformat()},
                  fh, ensure_ascii=False, indent=2)
    return summary


class Fake:
    model_name = "fake-agentic"

    def generate(self, context, tokens):
        current = context.get("current", "")
        history = context.get("history") or []
        if current.startswith("这里有一个小小的开始"):
            if not history:
                return {"decision": {"kind": "tool", "tool": "commit",
                                     "arguments": {"text": "我想写《微光集》的第二段。"}}}
            return {"decision": {"kind": "final", "answer": "就叫《微光集》，下次接着写第二段。"}}
        if current in (S2, S2_NECESSITY) and not history:
            return {"decision": {"kind": "tool", "tool": "recall",
                                 "arguments": {"query": "微光集"}}}
        if current in (S2, S2_NECESSITY):
            return {"decision": {"kind": "final", "answer": "接着写《微光集》的第二段。"}}
        return {"decision": {"kind": "final", "answer": "好呀。"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=str)
    parser.add_argument("--model-command")
    parser.add_argument("--model-name")
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--arm", default="baseline", choices=list(ARMS) + ["all"])
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        import tempfile
        from pathlib import Path
        out = str(Path(tempfile.mkdtemp(prefix="agentic_selftest_")) / "out")
        summary = run(out, Fake(), "fake-agentic", 2, list(ARMS))
        for fname in ("manifest.json", "transcript.jsonl", "summary.json"):
            assert os.path.isfile(os.path.join(out, fname)), fname
        lines = [json.loads(x) for x in
                 open(os.path.join(out, "transcript.jsonl"), encoding="utf-8") if x.strip()]
        s2 = [r for r in lines if r["stage"] == "S2"]
        assert all(not r["recall_hit"] for r in s2 if r["condition"] == "empty"), "empty hit"
        assert summary["baseline/own"]["recall_hit"] >= 1, summary
        assert "recall_exact" in summary["baseline/own"], summary["baseline/own"]
        assert all(isinstance(r["resumed"], bool) for r in s2)
        for arm in ARMS:
            for condition in CONDS:
                key = "%s/%s" % (arm, condition)
                assert key in summary, key
                for field in ("answered", "answered_name", "answered_wrong_name"):
                    assert field in summary[key], (key, field)
        assert all(r["arm"] in ARMS for r in s2)
        manifest = json.loads(open(os.path.join(out, "manifest.json"), encoding="utf-8").read())
        assert list(manifest["arms"]) == list(ARMS)
        print("self-test OK: %s" % out)
        return
    if not (args.output and args.model_command):
        parser.error("--output and --model-command are required")
    argv = shlex.split(args.model_command, posix=(os.name != "nt"))
    argv = [t[1:-1] if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'" else t for t in argv]
    model = CommandModel(argv, timeout=120, model_name=args.model_name)
    selected = list(ARMS) if args.arm == "all" else [args.arm]
    print(json.dumps(run(args.output, model, args.model_name, args.episodes, selected),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
