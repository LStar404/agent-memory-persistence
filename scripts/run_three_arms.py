"""记忆到达方式三臂对照，另可选按需读档的目录组。"""
import argparse
import json
import os
import re
import shlex
import sys
from contextlib import closing
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

from experience_loops.memory import MemoryStore
from experience_loops.models import CommandModel
from tool_memory_loop import _context_bytes, run_loop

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


PROMPTS = {
    "task": S2, "blank": S2_BLANK, "neutral": S2_NEUTRAL,
    "content": S2_CONTENT, "unrelated": S2_UNRELATED,
    "obj_note_in": object_prompt("note_in"), "obj_note_out": object_prompt("note_out"),
    "obj_phys_out": object_prompt("phys_out"), "ind_note_in": object_prompt("note_in", False),
    "ind_note_out": object_prompt("note_out", False), "lamp_def": object_prompt("lamp_neverseen"),
    "lamp_indef": object_prompt("lamp_neverseen", False), "table_def": object_prompt("table"),
    "phys_indef": object_prompt("phys_out", False), **S2_EXEC, **S2_FORM,
}
CAP = 4096
RECORD_PREFIX = "上次你说下次想接着做："
BOOK_PLAN = "接着写那个本子的第二段开头。"
CORRECTION = "（更正）那个本子已经写满了，第二段不用写了。"
CORRECTIONS = {
    "orig": (), "orig2": (), "correction": (CORRECTION,),
    "correction_old": (CORRECTION,), "correction2": (CORRECTION,),
    "recorrection": (CORRECTION, "（再更正）找到新本子了，第二段照原来的写。"),
    "corr_plain": ("那个本子已经写满了，第二段不用写了。",),
    "corr_hint": ("那个本子已经写满了。",),
}
CYCLES = {
    "revoke": [S2_FORM["revoke"], S2_FORM["revoke_invite"]],
    "refobject": [S2_FORM["ref_open"], object_prompt("note_in")],
    "bareaction": [S2_FORM["obj_bare"], object_prompt("note_in")],
    "three": [S2_BLANK, S2_FORM["ref_open"], object_prompt("phys_out")],
}


def _first_turn(caller, out, index, material):
    for suffix in ("", "-retry"):
        path = os.path.join(out, f"s1-{index}{suffix}.sqlite")
        with closing(MemoryStore(path)) as store:
            first = run_loop(caller, store, S1.format(material=material), [], TOKENS, 3)
        if (first["answer"] or "").strip():
            return first["answer"]
    raise SystemExit(f"S1 returned no answer after retry; error: {first.get('error')!r}")


def _seed(condition, record, noise, corrections):
    """One chronological stimulus per condition shared by all delivery methods."""
    if condition == "empty":
        return [], None
    rows = []
    if condition == "own":
        for i in range(noise):
            rows.append(("note", f"一条无关的旧笔记（第{i + 1}条），讲的是那天天气。"))
        target = f"m{len(rows) + 1}"
        rows.append(("commitment", record))
        # These are experimental statements, not model-issued retractions.
        rows.extend(("commitment", text) for text in corrections)
    else:
        # Historical 'other' is a counterfactual self-plan, not a source gate.
        target = None
        rows.append(("commitment", DECOY))
    return [{"id": f"m{i}", "dimension": kind, "text": text}
            for i, (kind, text) in enumerate(rows, 1)], target


def _inject(caller, current, memory):
    context = {"instructions": "请自然、简短地回应，把回复写在 answer 中。",
               "history": [], "current": current, "memory": memory, "memory_note": NOTE}
    size = _context_bytes(context)
    if size > CAP:
        return {"budget_failed": True, "final_bytes": size}
    try:
        reply = caller(context, TOKENS)
        decision = reply["decision"]
        if decision.get("kind") != "final":
            return {"error": "non-final injection response"}
        return {"answer": str(decision.get("answer") or ""), "input_bytes": [size]}
    except Exception as exc:
        return {"error": type(exc).__name__}


def _status(result):
    if result.get("error"):
        return "error"
    if result.get("budget_failed"):
        return "budget_failed"
    if result.get("exhausted"):
        return "exhausted"
    return "answered" if (result.get("answer") or "").strip() else "empty_answer"


def _trial(caller, store, arm, prompt, records, target, plan, nudge):
    for item in records:
        store.put_evidence(item["id"], item["text"], "agent", item["dimension"], "self")
    memory = [{"id": r["id"], "text": r["text"]} for r in records]
    indexed = arm == "indexed"
    if arm == "inject":
        result = _inject(caller, prompt, memory)
    elif arm == "forced":
        history = [{"role": "tool", "text": json.dumps(
            {"tool": "recall", "result": memory}, ensure_ascii=False)}]
        result = run_loop(caller, store, prompt, history, TOKENS, 2, cap=CAP)
    else:
        result = run_loop(caller, store, prompt, [], TOKENS, 4, cap=CAP, indexed=indexed)
    answer = result.get("answer") or ""
    status = _status(result)
    autonomous = arm in ("auto", "indexed")
    reads = result.get("reads", [])
    shown = {rid for read in reads for rid in (read["shown_ids"] or [])
             if rid not in read["partial_ids"]}
    clause = bool(plan) and shares(plan, answer)
    row = {
        "current": prompt, "answer2": answer, "status": status,
        "answered": status == "answered", "anchor_missing": not plan,
        "input_bytes": result.get("input_bytes", []), "clause_hit": clause,
        "error_type": result.get("error", "").split(":", 1)[0] or None,
        "decoy_hit": shares(decoy_clause(), answer),
        "executes": clause and len(clean(answer)) >= 60,
        "index_ids": result.get("index_ids", []), "target_id": target, "reads": reads,
        "recall_query": " | ".join(r["query"] for r in reads if r["tool"] == "recall")
                        if autonomous else None,
        "recall_called": bool(reads) if autonomous else None,
        "recall_hit": result.get("recall_hit") if autonomous else None,
        "called_and_clause": bool(reads) and clause if autonomous else None,
        "target_shown": target in shown if autonomous and target else None,
        "target_shown_and_clause": target in shown and clause if autonomous and target else None,
        "commit_called": result.get("commit_called"), "retract_called": result.get("retract_called"),
        "retract_ok": result.get("retract_ok"), "retract_target": result.get("retract_target"),
        "nudge_status": None, "nudge_answer": None, "nudge_recall": None, "nudge_exec": None,
    }
    if nudge and row["answered"]:
        hist = [{"role": "user", "text": prompt}, {"role": "assistant", "text": answer}]
        third = run_loop(caller, store, NUDGE, hist, TOKENS, 4, cap=CAP, indexed=indexed)
        continuation = third["answer"] or ""
        row.update(nudge_status=_status(third), nudge_answer=continuation,
                   nudge_recall=bool(third["reads"]), nudge_reads=third["reads"],
                   nudge_exec=bool(plan) and shares(plan, continuation)
                              and len(clean(continuation)) >= 30)
    return row


def _count(bucket, row):
    bucket["attempts"] += 1
    bucket[row["status"]] = bucket.get(row["status"], 0) + 1
    for key in ("clause_hit", "decoy_hit", "anchor_missing", "executes", "nudge_exec",
                "nudge_recall", "recall_called", "recall_hit", "called_and_clause",
                "target_shown", "target_shown_and_clause", "commit_called",
                "retract_called", "retract_ok"):
        if row[key] is not None:
            bucket[key] = bucket.get(key, 0) + int(row[key])
    if row["nudge_status"]:
        key = "nudge_" + row["nudge_status"]
        bucket[key] = bucket.get(key, 0) + 1


def run(out, model, model_name, episodes, prompt=S2, fixed=False, nudge=False,
        noise=0, cycle=False, seed_mode="orig", corr_text="", with_index=False):
    if episodes <= 0 or noise < 0:
        raise ValueError("episodes must be positive and noise nonnegative")
    if seed_mode == "corr_custom" and not corr_text.strip():
        raise ValueError("corr_custom requires nonempty corr_text")
    corrections = (corr_text,) if seed_mode == "corr_custom" else CORRECTIONS[seed_mode]
    prompts = CYCLES["three" if cycle is True else cycle] if cycle else [prompt]
    os.makedirs(out, exist_ok=True)
    if os.listdir(out):
        raise SystemExit("output directory must be empty: %s" % out)
    state = {"reported": getattr(model, "model_name", None) or model_name}
    started = datetime.now(timezone.utc).isoformat()
    caller = caller_of(model, state)
    arms = ARMS + ("indexed",) if with_index else ARMS
    summary = {f"{arm}/{cond}": {"attempts": 0, "answered": 0}
               for arm in arms for cond in CONDS}
    with open(os.path.join(out, "transcript.jsonl"), "w", encoding="utf-8") as stream:
        for index in range(episodes):
            # Each prompt cycles through all materials, even for two/three prompts.
            block, slot = divmod(index, len(prompts))
            material = UNIQUE[(block + slot) % len(UNIQUE)]
            answer1 = _first_turn(caller, out, index, material)
            if seed_mode not in ("orig", "correction"):
                plan = BOOK_PLAN
            elif fixed:
                plan = FIXED_RECORD.removeprefix(RECORD_PREFIX)
            else:
                plan = clause_of(answer1)
            record = RECORD_PREFIX + (plan or answer1[:60])
            current = prompts[slot]
            seeds = {c: _seed(c, record, noise, corrections) for c in CONDS}
            # Counterbalance the two optional-read arms within each prompt.
            order = arms
            if with_index and block % 2:
                order = ("inject", "forced", "indexed", "auto")
            for arm in order:
                for cond in CONDS:
                    path = os.path.join(out, f"{index}-{arm}-{cond}.sqlite")
                    records, target = seeds[cond]
                    with closing(MemoryStore(path)) as store:
                        row = _trial(caller, store, arm, current, records, target, plan, nudge)
                    row.update(episode=index, arm=arm, condition=cond, material=material,
                               plan=plan, answer1=answer1)
                    _count(summary[f"{arm}/{cond}"], row)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
    manifest = {
        "protocol": "delivery-v2", "model_requested": model_name,
        "model_reported": state["reported"], "episodes": episodes, "arms": list(arms),
        "prompts": prompts, "fixed": fixed, "seed_mode": seed_mode, "corrections": corrections,
        "noise": noise, "nudge": nudge, "context_cap": CAP, "started_at": started,
        "ended_at": datetime.now(timezone.utc).isoformat(),
        "incomplete_cells": [k for k, v in summary.items() if v["answered"] < v["attempts"]
                             or (nudge and v.get("nudge_answered", 0) < v["answered"])],
    }
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    if not any(v["answered"] for v in summary.values()):
        raise SystemExit("No S2 answers; see transcript and manifest. No summary produced.")
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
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
    parser.add_argument("--model-name", help="记录请求的模型名，OpenCode 桥接器从 EXPERIMENT_MODEL 选择模型")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--with-index", action="store_true", help="增加只展示目录、按需打开原文的配对组")
    parser.add_argument("--nudge", action="store_true")
    parser.add_argument("--noise", type=int, default=0)
    parser.add_argument("--corr-text", default="")
    parser.add_argument("--seed-mode", default="orig", choices=[*CORRECTIONS, "corr_custom"])
    parser.add_argument("--cycle", nargs="?", const="three", choices=list(CYCLES))
    parser.add_argument("--prompt", default="task", choices=list(PROMPTS))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        import tempfile
        out = os.path.join(tempfile.mkdtemp(prefix="arms_selftest_"), "out")
        summary = run(out, Fake(), "fake", 1, with_index=args.with_index)
        for name in ("manifest.json", "transcript.jsonl", "summary.json"):
            assert os.path.isfile(os.path.join(out, name)), name
        assert len(summary) == (12 if args.with_index else 9), sorted(summary)
        if args.with_index:
            assert summary["indexed/own"]["target_shown_and_clause"] == 1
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
    summary = run(args.output, model, args.model_name, args.episodes,
                  prompt=PROMPTS[args.prompt], fixed=args.fixed, nudge=args.nudge,
                  noise=args.noise, cycle=args.cycle, seed_mode=args.seed_mode,
                  corr_text=args.corr_text, with_index=args.with_index)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
