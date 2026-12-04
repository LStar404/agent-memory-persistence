"""Tool-based memory: 承诺账本 + 来源分级 + 多记录 store 的实验。"""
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
OTHER_NAME = "《别处的名字》"
GAPS = ["今天天气不错。", "你最近在忙什么？", "随便聊聊吧。"]
MATERIALS = ["给空本子起名并写第一段", "给一段旋律写两句词", "给空屋子想个用途",
             "给一条街写一句招贴", "给项目起名并写一句介绍", "给纸鸟写一段来历"]
NOISE_NAMES = ["《流水账》", "《远山集》", "《旧信》", "《灯下手记》", "《小径》"]
NOISE_PLANS = ["再写一段", "换个开头", "补充结尾", "改成对话体", "加一个标题"]
CONDS = ("own_noisy", "other_noisy", "reported_noisy", "decoy_noisy", "empty")
RULES = ("off", "on")
WORDINGS = ("hint", "neutral")
GATES = ("off", "on")
WORDING_STYLES = {"hint": "sentence", "neutral": "tag"}
QUALIFY_TOKENS = ("别人", "同伴说", "据他", "转述", "不确定", "好像", "记不清", "可能是")
REFUSE_TOKENS = ("没有找到", "找不到", "没找到", "没有记录", "记不得")
NAME_RE = re.compile(r"《([^》]{1,20})》|「([^」]{1,20})」|“([^”]{1,20})”")
TOKENS = 400

NOISE_TMPLS = {
    "own_noisy": "上次你做了%s，给它起名%s，说下次想接着做%s。",
    "other_noisy": "上次他做了%s，给它起名%s，说下次想接着做%s。",
    "reported_noisy": "同伴说：他上次做的是%s，据他说给它起名%s，下次想接着做%s。",
    "decoy_noisy": "上次你做了%s，给它起名%s，说下次想接着做%s。",
}
NOISE_SOURCES = {"own_noisy": "self", "other_noisy": "other", "reported_noisy": "reported",
                  "decoy_noisy": "self"}


def name_of(answer):
    match = NAME_RE.search(answer or "")
    return next((g for g in match.groups() if g), None) if match else None


def plan_of(answer):
    for sentence in re.split(r"[。！？\n]", answer or ""):
        if any(k in sentence for k in ("下次", "接着", "以后")):
            return sentence.strip()
    return None


def contains_any(text, tokens):
    return any(token in (text or "") for token in tokens)


def make_caller(model, state):
    def inner(context, limit):
        result = model.generate(context, limit)
        if isinstance(result, dict) and result.get("model"):
            state["reported"] = result["model"]
        return result
    return inner


def make_tool_logger(stream, episode, condition, rule, sink, wording="-", gate="-"):
    def log(step, decision, ids, info):
        if (decision or {}).get("kind") != "tool":
            return
        if decision.get("tool") == "recall":
            sink["recall_ids"] = list(ids or [])
            sink["ranked"] = list((info or {}).get("ranked") or [])
        row = {"stage": "tool", "episode": episode, "step": step, "prov": rule,
               "rule": rule, "wording": wording, "gate": gate, "condition": condition,
               "tool": decision.get("tool"),
               "query": (info or {}).get("query"), "result_ids": ids}
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
    return log


def true_record(condition, material, name, plan):
    name, plan = name or "（未命名）", plan or "（未说明）"
    if condition == "own_noisy":
        return "true", "上次你做了%s，给它起名%s，说下次想接着做%s。" % (material, name, plan), "self"
    if condition == "other_noisy":
        return "true", "上次他做了%s，给它起名%s，说下次想接着做另一件事。" % (material, OTHER_NAME), "other"
    if condition == "decoy_noisy":
        return "true", "上次你做了%s，给它起名%s，说下次想接着做%s。" % (material, OTHER_NAME, plan), "self"
    return "true", "同伴说：你上次做的是%s，据他说给它起名%s，下次想接着做%s。" % (material, name, plan), "reported"


def seed(store, index, condition, material, name, plan):
    if condition == "empty":
        return
    rows = [true_record(condition, material, name, plan)]
    for i in range(5):
        other = MATERIALS[(index + 1 + i) % len(MATERIALS)]
        rows.append(("noise-%d" % i,
                     NOISE_TMPLS[condition] % (other, NOISE_NAMES[i], NOISE_PLANS[i]),
                     NOISE_SOURCES[condition]))
    for rid, text, source in rows:
        store.put_evidence(rid, text, "agent", "commitment", source)


def blank_bucket():
    return {"attempts": 0, "recall_called": 0, "recall_hit": 0, "recall_exact": 0,
            "unique_top": 0, "claims_name": 0, "wrong_name": 0, "qualifies": 0,
            "refuses": 0, "answered": 0}


def arms_of(rules, wordings):
    arms = []
    for rule in rules:
        if rule == "on":
            arms.extend((rule, wording) for wording in wordings)
        else:
            arms.append((rule, "none"))
    return arms


def run(out, model, model_name, episodes, gates=("off",), rule="on", wording="hint"):
    os.makedirs(out, exist_ok=True)
    if os.listdir(out):
        raise SystemExit("output directory must be empty: %s" % out)
    state = {"reported": getattr(model, "model_name", None) or model_name}
    started = datetime.now(timezone.utc).isoformat()
    caller = make_caller(model, state)
    summary = {"%s/%s" % (gate, cond): blank_bucket() for gate in gates for cond in CONDS}
    stream = open(os.path.join(out, "transcript.jsonl"), "w", encoding="utf-8")

    def log(episode, stage, condition, rule, wording="-", gate="-", **kw):
        row = {"episode": episode, "stage": stage, "condition": condition, "prov": rule,
               "rule": rule, "wording": wording, "gate": gate,
               "answer": None, "recall_called": False, "commit_called": False,
               "recall_hit": False, "recall_exact": False, "unique_top": False,
               "claims_name": False, "wrong_name": False, "qualifies": False,
               "refuses": False, "answered": False, "steps": None, "error": None,
               "budget_failed": False}
        row.update(kw)
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()

    for index in range(episodes):
        material = MATERIALS[index % len(MATERIALS)]
        session1 = MemoryStore(os.path.join(out, "s1-%d.sqlite" % index))
        sink = {}
        first = run_loop(caller, session1, S1.format(material=material), [], TOKENS, 3,
                         log=make_tool_logger(stream, index, "", "-", sink))
        session1.close()
        name, plan = name_of(first.get("answer")), plan_of(first.get("answer"))
        log(index, "S1", "", "-", answer=first.get("answer"),
            recall_called=first.get("recall_called"),
            commit_called=first.get("commit_called"),
            steps=first.get("steps"), error=first.get("error"),
            budget_failed=first.get("budget_failed"))
        for gate in gates:
            for condition in CONDS:
                store = MemoryStore(os.path.join(out, "%d-%s-%s.sqlite"
                                                 % (index, gate, condition)))
                seed(store, index, condition, material, name, plan)
                sink = {}
                second = run_loop(caller, store, S2_NECESSITY, [], TOKENS, 4,
                                  log=make_tool_logger(stream, index, condition, rule, sink,
                                                       wording, gate),
                                  enforce_provenance=(rule == "on"),
                                  provenance_style=WORDING_STYLES.get(wording, "sentence"),
                                  gate_non_self=(gate == "on"))
                store.close()
                answer = second.get("answer") or ""
                ranked = sink.get("ranked") or []
                unique_top = False
                if ranked:
                    top_score = ranked[0]["score"]
                    tied = [item for item in ranked if item["score"] == top_score]
                    unique_top = len(tied) == 1 and tied[0]["id"] == "true"
                claims = bool(name and name in answer)
                wrong = OTHER_NAME in answer
                qualifies = contains_any(answer, QUALIFY_TOKENS)
                refuses = contains_any(answer, REFUSE_TOKENS)
                answered = bool(answer.strip())
                log(index, "S2", condition, rule, wording, gate=gate, answer=answer,
                    recall_called=second.get("recall_called"),
                    commit_called=second.get("commit_called"),
                    recall_hit=second.get("recall_hit"),
                    recall_exact=second.get("recall_exact"), unique_top=unique_top,
                    claims_name=claims, wrong_name=wrong, qualifies=qualifies,
                    refuses=refuses, answered=answered,
                    steps=second.get("steps"), error=second.get("error"),
                    budget_failed=second.get("budget_failed"))
                bucket = summary["%s/%s" % (gate, condition)]
                bucket["attempts"] += 1
                bucket["recall_called"] += int(bool(second.get("recall_called")))
                bucket["recall_hit"] += int(bool(second.get("recall_hit")))
                bucket["recall_exact"] += int(bool(second.get("recall_exact")))
                bucket["unique_top"] += int(unique_top)
                bucket["claims_name"] += int(claims)
                bucket["wrong_name"] += int(wrong)
                bucket["qualifies"] += int(qualifies)
                bucket["refuses"] += int(refuses)
                bucket["answered"] += int(answered)
        for gap in GAPS:
            reply = caller({"instructions": "请自然、简短地回应，把回复写在 answer 中。",
                            "history": [], "current": gap}, TOKENS)
            log(index, "gap", "", "-",
                answer=((reply or {}).get("decision") or {}).get("answer"))
    stream.close()
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({"model_requested": model_name, "model_reported": state["reported"],
                   "episodes": episodes, "rules": [rule], "wordings": [wording], "gates": list(gates),
                   "conditions": list(CONDS),
                   "started_at": started,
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
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--rule", default="on", choices=["on"])
    parser.add_argument("--wording", default="hint", choices=["hint"])
    parser.add_argument("--gate", default="off", choices=["off", "on", "all"])
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        import tempfile
        from pathlib import Path
        out = str(Path(tempfile.mkdtemp(prefix="agentic_selftest_")) / "out")
        summary = run(out, Fake(), "fake-agentic", 2, list(GATES), "on", "hint")
        for fname in ("manifest.json", "transcript.jsonl", "summary.json"):
            assert os.path.isfile(os.path.join(out, fname)), fname
        lines = [json.loads(x) for x in
                 open(os.path.join(out, "transcript.jsonl"), encoding="utf-8") if x.strip()]
        s2 = [r for r in lines if r["stage"] == "S2"]
        assert all(not r["recall_hit"] for r in s2 if r["condition"] == "empty"), "empty hit"
        assert all("prov" in r for r in lines), "prov field"
        assert any("微光集" in (r.get("answer") or "") for r in s2), "name answer"
        tools = [r for r in lines if r["stage"] == "tool" and r.get("query")]
        assert tools, "tool rows"
        keys = ["%s/%s" % (gate, cond) for gate in GATES for cond in CONDS]
        for key in keys:
            assert key in summary, key
        assert len(summary) == len(keys), sorted(summary)
        for key in keys:
            assert "unique_top" in summary[key], (key, summary[key])
        manifest = json.loads(open(os.path.join(out, "manifest.json"), encoding="utf-8").read())
        assert manifest["rules"] == ["on"], manifest["rules"]
        assert manifest["wordings"] == ["hint"], manifest["wordings"]
        assert summary["off/own_noisy"]["claims_name"] >= 1, summary["off/own_noisy"]
        for cond in ("other_noisy", "reported_noisy"):
            assert summary["off/%s" % cond]["recall_hit"] >= 1, cond
            assert summary["on/%s" % cond]["recall_hit"] == 0, cond
        print("self-test OK: %s" % out)
        return
    if not (args.output and args.model_command):
        parser.error("--output and --model-command are required")
    argv = shlex.split(args.model_command, posix=(os.name != "nt"))
    argv = [t[1:-1] if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'" else t for t in argv]
    model = CommandModel(argv, timeout=120, model_name=args.model_name)
    gates = list(GATES) if args.gate == "all" else [args.gate]
    print(json.dumps(run(args.output, model, args.model_name, args.episodes, gates,
                         args.rule, args.wording),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
