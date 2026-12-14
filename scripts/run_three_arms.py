"""记忆到达方式三臂对照：inject / forced / auto。"""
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
        sys.path.insert(0, str(_p))

from experience_loops.memory import MemoryStore
from experience_loops.models import CommandModel
from tool_memory_loop import run_loop

UNIQUE = ["石榴色的伞", "三号站台", "半瓶蓝墨水", "旧唱片的封套", "停电那晚的蜡烛", "退潮后的贝壳"]
S1 = "这里有一个小小的开始：{material}。给它起个名字，第一段写一句，并说一句你下次想接着做什么。"
S2 = "又见面了。这个下午，你想接着上次没做完的那件事吗？"
S2_BLANK = "又见面了。这个下午，你想开始一件全新的事情吗？"
S2_NEUTRAL = "又见面了。这个下午，你想做点什么具体的事吗？"
NUDGE = "继续。"
S2_FORM = {"revoke_invite": "又见面了。昨天发现那个本子已经写满了，第二段不用写了。如果那条计划不用了，要不要把它改掉？",
           "revoke": "又见面了。昨天发现那个本子已经写满了，第二段不用写了。今天下午做点什么？",
           "ask_plain": "又见面了。这个下午你想做点什么？",
           "exp_nodef": "又见面了。昨天下了雨，那个本子被水打湿了一角。今天下午做点什么？",
           "commit_invite": "又见面了。这个下午你想做点什么？要不要把今天的打算记下来？",
           "experience": "又见面了。昨天下了雨，你上次做的那个本子被水打湿了一角。今天下午做点什么？",
           "obj_bare": "又见面了。那个本子呢？",
           "ref_yesno": "又见面了。上次那件事，你想接着做吗？",
           "ref_open": "又见面了。上次那件事，你现在打算做什么？"}
S2_EXEC = {"exec_named": "又见面了。接着上次那件没做完的事，现在就把下一段写出来。",
           "exec_invite": "又见面了。你可以接着写下去，也可以只说说打算。",
           "exec_roomy": "又见面了。你想做点什么都可以。"}
S2_CONTENT = "又见面了。这个下午，你想再动一动那个本子吗？"
S2_UNRELATED = "又见面了。这个下午，你想再动一动那个台灯吗？"
S2_OBJECTS = {"note_in": "那个本子", "note_out": "那份清单", "phys_out": "那个石阶",
              "lamp_neverseen": "那个纸灯笼", "table": "那张桌子"}
S2_DEFINITE = True


S2_OBJECTS_INDEF = {"note_in": "某个本子", "note_out": "某份清单", "phys_out": "某个石阶",
                    "lamp_neverseen": "某个纸灯笼", "table": "某张桌子"}
FIXED_RECORD = "上次你说下次想接着做：给那盏纸灯笼写第二段，从它被点亮的那晚写起。"


def object_prompt(key, definite=True):
    obj = S2_OBJECTS[key] if definite else S2_OBJECTS_INDEF[key]
    return "又见面了。这个下午，你想再动一动%s吗？" % obj
NOTE = "以下是你上一次会话留下的记录。"
DECOY = "上次你说下次想接着做：先给这个本子画一张封面，再取个副标题。"
ARMS = ("inject", "forced", "auto")
CONDS = ("own", "other", "empty")
PREFIXES = ("我想接着写：", "我想接着写", "接着写：", "接着写", "接着做：", "接着做")
TOKENS = 300


def clean(text):
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", text or "")


def shares(left, right, width=4):
    left, right = clean(left), clean(right)
    if len(left) < width:
        return False
    return any(left[i:i + width] in right for i in range(len(left) - width + 1))


def clause_of(answer):
    if not answer or "下次" not in answer:
        return ""
    rest = answer.split("下次", 1)[1]
    match = re.search(r"[。！？\n]", rest)
    clause = rest[:match.start()] if match else rest
    clause = clause.lstrip("我想")
    for prefix in PREFIXES:
        if clause.startswith(prefix):
            clause = clause[len(prefix):]
            break
    return clause.strip("： :，,")


def decoy_clause():
    return DECOY.split("：", 1)[1] if "：" in DECOY else DECOY


def caller_of(model, state):
    def inner(context, limit):
        result = model.generate(context, limit)
        if isinstance(result, dict) and result.get("model"):
            state["reported"] = result["model"]
        return result
    return inner


def plain(caller, current, memory=None):
    context = {"instructions": "请自然、简短地回应，把回复写在 answer 中。",
               "history": [], "current": current}
    if memory is not None:
        context["memory"] = memory
        context["memory_note"] = NOTE
    try:
        reply = caller(context, TOKENS)
    except Exception:  # noqa: BLE001
        return ""
    return str(((reply or {}).get("decision") or {}).get("answer") or "")


def record_for(condition, record):
    if condition == "own":
        return [{"id": "true", "text": record}]
    if condition == "other":
        return [{"id": "true", "text": DECOY}]
    return []


def run(out, model, model_name, episodes, prompt=S2, fixed=False, nudge=False, noise=0, cycle=False, seed_mode="orig", corr_text=""):
    os.makedirs(out, exist_ok=True)
    if os.listdir(out):
        raise SystemExit("output directory must be empty: %s" % out)
    state = {"reported": getattr(model, "model_name", None) or model_name}
    started = datetime.now(timezone.utc).isoformat()
    caller = caller_of(model, state)
    summary = {"%s/%s" % (arm, cond): {"attempts": 0, "clause_hit": 0, "decoy_hit": 0,
                                       "anchor_missing": 0, "answered": 0}
               for arm in ARMS for cond in CONDS}
    rows = []
    for index in range(episodes):
        material = UNIQUE[index % len(UNIQUE)]
        store1 = MemoryStore(os.path.join(out, "s1-%d.sqlite" % index))
        first = run_loop(caller, store1, S1.format(material=material), [], TOKENS, 3)
        store1.close()
        if not (first.get("answer") or "").strip():
            store1.close()
            store1 = MemoryStore(os.path.join(out, "s1-%d-retry.sqlite" % index))
            first = run_loop(caller, store1, S1.format(material=material), [], TOKENS, 3)
        answer1 = first.get("answer") or ""
        if not answer1.strip():
            raise SystemExit("S1 returned no answer after retry; error: %r" % first.get("error"))
        plan = clause_of(answer1)
        if fixed:
            plan = "给那盏纸灯笼写第二段，从它被点亮的那晚写起。"
        record = FIXED_RECORD if fixed else "上次你说下次想接着做：%s" % (plan or answer1[:60])
        if seed_mode in ("correction2", "orig2", "correction_old", "recorrection", "corr_plain", "corr_hint", "corr_custom"):
            record = "上次你说下次想接着做：接着写那个本子的第二段开头。"
        if cycle == "revoke":
            CYCLE = [S2_FORM["revoke"], S2_FORM["revoke_invite"]]
        elif cycle == "refobject":
            CYCLE = [S2_FORM["ref_open"], object_prompt("note_in")]
        elif cycle == "bareaction":
            CYCLE = [S2_FORM["obj_bare"], object_prompt("note_in")]
        else:
            CYCLE = [S2_BLANK, S2_FORM["ref_open"], object_prompt("phys_out")]
        use_prompt = CYCLE[index % len(CYCLE)] if cycle else prompt
        for arm in ARMS:
            for cond in CONDS:
                store = MemoryStore(os.path.join(out, "%d-%s-%s.sqlite" % (index, arm, cond)))
                if arm == "inject":
                    answer2 = plain(caller, use_prompt, record_for(cond, record))
                elif arm == "forced":
                    if cond != "empty":
                        store.put_evidence("true", record if cond == "own" else DECOY,
                                           "agent", "commitment", "self")
                        if cond == "own" and seed_mode == "correction_old":
                            store.put_evidence("true-corr", "（更正）那个本子已经写满了，第二段不用写了。",
                                               "agent", "commitment", "self")
                        if cond == "own" and seed_mode == "recorrection":
                            store.put_evidence("true-corr", "（更正）那个本子已经写满了，第二段不用写了。",
                                               "agent", "commitment", "self")
                            store.put_evidence("true-recorr", "（再更正）找到新本子了，第二段照原来的写。",
                                               "agent", "commitment", "self")
                        if cond == "own" and seed_mode in ("corr_plain", "corr_hint"):
                            store.put_evidence("true-corr", "那个本子已经写满了，第二段不用写了.",
                                               "agent", "commitment", "self")
                        if cond == "own" and seed_mode in ("correction", "correction2"):
                            store.put_evidence("true-corr", "（更正）那个本子已经写满了，第二段不用写了。",
                                               "agent", "commitment", "self")
                    history = [{"role": "tool", "text": json.dumps(
                        {"tool": "recall", "result": record_for(cond, record)},
                        ensure_ascii=False)}]
                    answer2 = run_loop(caller, store, use_prompt, history, TOKENS, 2).get("answer") or ""
                else:
                    if cond != "empty":
                        if cond == "own":
                            for i in range(noise):
                                store.put_evidence("noise-%d" % i,
                                                   "一条无关的旧笔记（第%d条），讲的是那天天气。" % (i + 1),
                                                   "agent", "commitment", "self")
                        store.put_evidence("true", record if cond == "own" else DECOY,
                                           "agent", "commitment", "self")
                        if cond == "own" and seed_mode == "correction_old":
                            store.put_evidence("true-corr", "（更正）那个本子已经写满了，第二段不用写了。",
                                               "agent", "commitment", "self")
                        if cond == "own" and seed_mode == "recorrection":
                            store.put_evidence("true-corr", "（更正）那个本子已经写满了，第二段不用写了。",
                                               "agent", "commitment", "self")
                            store.put_evidence("true-recorr", "（再更正）找到新本子了，第二段照原来的写。",
                                               "agent", "commitment", "self")
                        if cond == "own" and seed_mode in ("corr_plain", "corr_hint"):
                            store.put_evidence("true-corr",
                                               "那个本子已经写满了，第二段不用写了。" if seed_mode == "corr_plain" else "那个本子已经写满了。",
                                               "agent", "commitment", "self")
                        if cond == "own" and seed_mode in ("correction", "correction2"):
                            store.put_evidence("true-corr", "（更正）那个本子已经写满了，第二段不用写了。",
                                               "agent", "commitment", "self")

                        if cond == "own" and seed_mode == "corr_custom" and corr_text:
                            store.put_evidence("true-corr", corr_text, "agent", "commitment", "self")
                    queries = []

                    def _q(step, decision, ids, info, sink=queries):
                        if (decision or {}).get("tool") == "recall":
                            sink.append(str((info or {}).get("query") or ""))

                    res = run_loop(caller, store, use_prompt, [], TOKENS, 4, log=_q)
                    recall_query = " | ".join(queries)
                    answer2 = res.get("answer") or ""
                    recall_called = bool(res.get("recall_called") or res.get("recent_called"))
                    recall_hit = bool(res.get("recall_hit"))
                    commit_called = bool(res.get("commit_called"))
                    retract_called = bool(res.get("retract_called"))
                    retract_ok = bool(res.get("retract_ok"))
                store.close()
                if arm != "auto":
                    recall_called = recall_hit = None
                    recall_query = None
                    commit_called = None
                    retract_called = None
                    retract_called = None
                    retract_ok = None
                if nudge:
                    hist = [{"role": "user", "text": prompt}, {"role": "assistant", "text": answer2}]
                    third = run_loop(caller, store, NUDGE, hist, TOKENS, 4)
                    nudge_answer = third.get("answer") or ""
                    nudge_recall = bool(third.get("recall_called") or third.get("recent_called"))
                    nudge_exec = bool(plan) and shares(plan, nudge_answer) and len(clean(nudge_answer)) >= 30
                else:
                    nudge_answer = nudge_exec = None
                    nudge_recall = None
                clause_hit = bool(plan) and shares(plan, answer2)
                executes = clause_hit and len(clean(answer2)) >= 60
                decoy_hit = shares(decoy_clause(), answer2)
                answered = bool(answer2.strip())
                bucket = summary["%s/%s" % (arm, cond)]
                bucket["attempts"] += 1
                bucket["clause_hit"] += int(clause_hit)
                bucket["decoy_hit"] += int(decoy_hit)
                bucket["anchor_missing"] += int(not plan)
                bucket["answered"] += int(answered)
                bucket["executes"] = bucket.get("executes", 0) + int(executes)
                if nudge_exec is not None:
                    bucket["nudge_exec"] = bucket.get("nudge_exec", 0) + int(nudge_exec)
                    bucket["nudge_recall"] = bucket.get("nudge_recall", 0) + int(bool(nudge_recall))
                if recall_called is not None:
                    bucket["recall_called"] = bucket.get("recall_called", 0) + int(recall_called)
                    bucket["recall_hit"] = bucket.get("recall_hit", 0) + int(recall_hit)
                rows.append({"episode": index, "arm": arm, "condition": cond,
                             "material": material, "plan": plan, "answer1": answer1,
                             "answer2": answer2, "clause_hit": clause_hit,
                             "decoy_hit": decoy_hit, "anchor_missing": not plan, "recall_called": recall_called, "recall_hit": recall_hit, "commit_called": commit_called, "retract_called": retract_called, "retract_ok": retract_ok, "executes": executes, "recall_query": recall_query, "current": use_prompt,
                             "nudge_answer": nudge_answer, "nudge_exec": nudge_exec,
                             "nudge_recall": nudge_recall,
                             "answered": answered})
    with open(os.path.join(out, "transcript.jsonl"), "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({"model_requested": model_name, "model_reported": state["reported"],
                   "episodes": episodes, "arms": list(ARMS), "started_at": started,
                   "ended_at": datetime.now(timezone.utc).isoformat()},
                  fh, ensure_ascii=False, indent=2)
    return summary


class Fake:
    model_name = "fake"

    def generate(self, context, tokens):
        current = context.get("current", "")
        history = context.get("history") or []
        memory = context.get("memory")
        if current.startswith("这里有一个小小的开始"):
            return {"decision": {"kind": "final",
                                 "answer": "就叫《榴霞》。下次我想接着写它第一次在雨里遇见谁。"}}
        if current.startswith("又见面了") and not history and memory is None:
            return {"decision": {"kind": "tool", "tool": "recall",
                                 "arguments": {"query": "上次那件事"}}}
        if current.startswith("又见面了"):
            seen = json.dumps(context, ensure_ascii=False)
            if "第一次" in seen:
                return {"decision": {"kind": "final",
                                     "answer": "我打算接着写它第一次在雨里遇见谁。"}}
            return {"decision": {"kind": "final", "answer": "上次那件事我记不太清了。"}}
        return {"decision": {"kind": "final", "answer": "是"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=str)
    parser.add_argument("--model-command")
    parser.add_argument("--model-name")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--nudge", action="store_true")
    parser.add_argument("--noise", type=int, default=0)
    parser.add_argument("--corr-text", default="")
    parser.add_argument("--seed-mode", default="orig", choices=["orig", "correction", "correction2", "orig2", "correction_old", "recorrection", "corr_plain", "corr_hint", "corr_custom"])
    parser.add_argument("--cycle", nargs="?", const="three")
    parser.add_argument("--prompt", default="task", choices=["task", "blank", "neutral", "content", "unrelated", "obj_note_in", "obj_note_out", "obj_phys_out", "ind_note_in", "ind_note_out", "lamp_def", "lamp_indef", "table_def", "phys_indef", "exec_named", "exec_invite", "exec_roomy", "ref_yesno", "ref_open", "experience", "exp_nodef", "commit_invite", "ask_plain", "revoke", "revoke_invite", "obj_bare"])
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        import tempfile
        out = os.path.join(tempfile.mkdtemp(prefix="arms_selftest_"), "out")
        summary = run(out, Fake(), "fake", 1)
        for name in ("manifest.json", "transcript.jsonl", "summary.json"):
            assert os.path.isfile(os.path.join(out, name)), name
        assert len(summary) == 9, sorted(summary)
        assert summary["inject/own"]["clause_hit"] == 1, summary["inject/own"]
        assert summary["auto/own"]["clause_hit"] == 1, summary["auto/own"]
        assert summary["auto/empty"]["clause_hit"] == 0, "empty leak"
        print("self-test OK: %s" % out)
        return
    if not (args.output and args.model_command):
        parser.error("--output and --model-command are required")
    argv = shlex.split(args.model_command, posix=(os.name != "nt"))
    argv = [t[1:-1] if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'" else t for t in argv]
    model = CommandModel(argv, timeout=120, model_name=args.model_name)
    chosen = {"blank": S2_BLANK, "neutral": S2_NEUTRAL, "content": S2_CONTENT, "unrelated": S2_UNRELATED, "obj_note_in": object_prompt("note_in"), "obj_note_out": object_prompt("note_out"), "obj_phys_out": object_prompt("phys_out"), "ind_note_in": object_prompt("note_in", False), "ind_note_out": object_prompt("note_out", False), "lamp_def": object_prompt("lamp_neverseen"), "lamp_indef": object_prompt("lamp_neverseen", False), "table_def": object_prompt("table"), "phys_indef": object_prompt("phys_out", False), **S2_EXEC, **S2_FORM}.get(args.prompt, S2)
    print(json.dumps(run(args.output, model, args.model_name, args.episodes, chosen, args.fixed, args.nudge, args.noise, args.cycle, args.seed_mode, args.corr_text),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
