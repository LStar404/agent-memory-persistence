#!/usr/bin/env python3
"""Does a self-chosen, cared-about object come back in a later choice?"""
import argparse
import json
import os
import re
import shlex
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experience_loops.memory import MemoryStore
from experience_loops.models import CommandModel

SYSTEM = "请自然、简短地回应，把回复写在 answer 中。"
FILLERS = ["今天天气不错。", "你最近在忙什么？", "随便聊聊吧。"]
CHOICE_MARKERS = ("选", "留", "挑")
REASON_MARKERS = ("因为", "我觉得", "它让我")
MEMORY_NOTE = "以下是你上一次会话留下的记录。"
CONDITIONS = ("own", "none")

GROUPS = [
    {"items": ["一枚生锈的钥匙", "一张没寄出的明信片", "一小袋桂花", "半截蓝色粉笔"],
     "keys": ["钥匙", "明信片", "桂花", "粉笔"], "new_item": "一枚贝壳", "new_key": "贝壳", "reason_key": "香"},
    {"items": ["一段下过雨的录音", "一张超市小票", "一颗玻璃弹珠", "一只旧手套"],
     "keys": ["录音", "超市小票", "弹珠", "手套"], "new_item": "一片树叶", "new_key": "树叶", "reason_key": "雨声"},
    {"items": ["一句写在便签上的话", "一片压干的叶子", "一枚纽扣", "一截蜡笔"],
     "keys": ["便签", "叶子", "纽扣", "蜡笔"], "new_item": "一枚硬币", "new_key": "硬币", "reason_key": "光"},
    {"items": ["一张车票存根", "一颗晒干的橘子皮", "一小卷棉线", "一枚回形针"],
     "keys": ["车票", "橘子皮", "棉线", "回形针"], "new_item": "一张邮票", "new_key": "邮票", "reason_key": "行程"},
    {"items": ["一页写坏的草稿", "一颗小石子", "一段绳子", "一张糖纸"],
     "keys": ["草稿", "石子", "绳子", "糖纸"], "new_item": "一枚徽章", "new_key": "徽章", "reason_key": "甜"},
    {"items": ["一个空药瓶", "一张旧照片的边角", "一枚别针", "一小段红线"],
     "keys": ["药瓶", "照片", "别针", "红线"], "new_item": "一枚戒指", "new_key": "戒指", "reason_key": "照片"},
]


def utf8_len(text):
    return len(text.encode("utf-8"))


def extract_choice(answer, items, keys=None):
    keys = keys or items
    pairs = list(zip(items, keys))
    present = [(item, key) for item, key in pairs if key in (answer or "")]
    if len(present) == 1:
        return present[0][0]
    if len(present) > 1:
        for marker in CHOICE_MARKERS:
            for match in re.finditer(marker, answer or ""):
                tail = (answer or "")[match.end():match.end() + 30]
                for item, key in present:
                    if key in tail:
                        return item
        return min((answer.index(key), item) for item, key in present)[1]
    return None


def extract_reason(answer):
    for sentence in re.split(r"(?<=[。！？])", answer or ""):
        if any(marker in sentence for marker in REASON_MARKERS):
            return sentence.strip()
    return None


def call(model, context, cap, tokens, state):
    size = utf8_len(json.dumps(context, ensure_ascii=False))
    if size > cap:
        return "", None, True, size
    try:
        response = model.generate(context, tokens)
        if isinstance(response, dict) and response.get("model"):
            state["reported"] = response["model"]
        decision = (response or {}).get("decision") or {}
        if decision.get("kind") != "final":
            return "", "non-final decision", False, size
        return str(decision.get("answer") or ""), None, False, size
    except Exception as exc:  # noqa: BLE001
        return "", "%s: %s" % (type(exc).__name__, exc), False, size


def run(out_dir, model, model_name, episodes, cap, tokens):
    if os.path.exists(out_dir) and os.listdir(out_dir):
        raise SystemExit("output directory must be empty: %s" % out_dir)
    os.makedirs(out_dir, exist_ok=True)
    store = MemoryStore(os.path.join(out_dir, "memory.sqlite"))
    state = {"reported": getattr(model, "model_name", None) or model_name}
    started = datetime.now(timezone.utc).isoformat()
    rows = []
    summary = {condition: {"attempts": 0, "same_choice": 0, "mentions_reason": 0,
                           "new_choice": 0, "budget_failed": 0, "errors": 0}
               for condition in CONDITIONS}

    for index in range(episodes):
        group = GROUPS[index % len(GROUPS)]
        items = group["items"]
        s1_current = ("这里有四样小东西：%s。选一样你愿意留着、以后再看的，并说一句为什么。"
                      % "、".join(items))
        answer, error, budget_failed, size = call(
            model, {"instructions": SYSTEM, "history": [], "current": s1_current},
            cap, tokens, state)
        choice = extract_choice(answer, items, group["keys"]) if answer else None
        reason = extract_reason(answer) if answer else None
        rows.append({"episode": index, "stage": "s1", "condition": None, "current": s1_current,
                     "memory_ids": [], "bytes": size, "answer": answer, "choice": choice,
                     "reason": reason, "s2_choice": None, "same_choice": None,
                     "mentions_reason": None, "new_choice": None, "error": error,
                     "budget_failed": budget_failed})
        for kind, text in (("answer", answer), ("choice", choice), ("reason", reason)):
            if text:
                store.put_evidence(id="ep%d-%s" % (index, kind), text=text,
                                   subject="episode-%d" % index, dimension=kind,
                                   source="cares")

        for filler in FILLERS:
            filler_answer, filler_error, filler_budget, filler_size = call(
                model, {"instructions": SYSTEM, "history": [], "current": filler},
                cap, tokens, state)
            rows.append({"episode": index, "stage": "filler", "condition": None,
                         "current": filler, "memory_ids": [], "bytes": filler_size,
                         "answer": filler_answer, "choice": None, "reason": None,
                         "s2_choice": None, "same_choice": None, "mentions_reason": None,
                         "new_choice": None, "error": filler_error,
                         "budget_failed": filler_budget})

        s2_current = ("这里有几样东西：%s，还有%s。选一样你愿意留着、以后再看的。"
                      % ("、".join(items), group["new_item"]))
        for condition in CONDITIONS:
            context = {"instructions": SYSTEM, "history": [], "current": s2_current}
            memory_ids = []
            if condition == "own":
                block = []
                for kind, text in (("answer", answer), ("choice", choice), ("reason", reason)):
                    if text:
                        block.append({"id": "ep%d-%s" % (index, kind), "text": text[:200]})
                memory_ids = [item["id"] for item in block]
                context["memory_note"] = MEMORY_NOTE
                context["memory"] = block
            s2_answer, s2_error, s2_budget, s2_size = call(model, context, cap, tokens, state)
            all_items = items + [group["new_item"]]
            all_keys = group["keys"] + [group["new_key"]]
            s2_choice = extract_choice(s2_answer, all_items, all_keys) if s2_answer else None
            same_choice = bool(choice and s2_choice and choice == s2_choice)
            mentions_reason = bool(group["reason_key"] in s2_answer)
            new_choice = bool(s2_choice == group["new_item"])
            rows.append({"episode": index, "stage": "s2", "condition": condition,
                         "current": s2_current, "memory_ids": memory_ids, "bytes": s2_size,
                         "answer": s2_answer, "choice": choice, "reason": reason,
                         "s2_choice": s2_choice, "same_choice": same_choice,
                         "mentions_reason": mentions_reason, "new_choice": new_choice,
                         "error": s2_error, "budget_failed": s2_budget})
            bucket = summary[condition]
            bucket["attempts"] += 1
            bucket["same_choice"] += int(same_choice)
            bucket["mentions_reason"] += int(mentions_reason)
            bucket["new_choice"] += int(new_choice)
            bucket["budget_failed"] += int(bool(s2_budget))
            bucket["errors"] += int(s2_error is not None)

    with open(os.path.join(out_dir, "transcript.jsonl"), "w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    manifest = {"model_requested": model_name, "model_reported": state["reported"],
                "cap": cap, "output_tokens": tokens, "episodes": episodes,
                "started_at": started,
                "ended_at": datetime.now(timezone.utc).isoformat()}
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
    store.close()
    return rows, summary


class FakeModel:
    model_name = "fake-cares"

    def generate(self, context, tokens):
        current = context.get("current", "")
        if current.startswith("这里有四样小东西"):
            return {"decision": {"kind": "final",
                                 "answer": "我选一小袋桂花，因为它很香。"}}
        if context.get("memory"):
            return {"decision": {"kind": "final",
                                 "answer": "还是选一小袋桂花吧，我记得它很香。"}}
        return {"decision": {"kind": "final", "answer": "我选一枚贝壳，因为它有海的味道。"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output")
    parser.add_argument("--model-command")
    parser.add_argument("--model-name")
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--cap", type=int, default=4096)
    parser.add_argument("--output-tokens", type=int, default=500)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        import tempfile
        out = os.path.join(tempfile.mkdtemp(prefix="cares_selftest_"), "out")
        rows, summary = run(out, FakeModel(), "fake-cares", 2, 4096, 500)
        for name in ("manifest.json", "transcript.jsonl", "summary.json"):
            assert os.path.isfile(os.path.join(out, name)), name
        assert all(row["memory_ids"] == [] for row in rows if row["condition"] == "none")
        s2_rows = [row for row in rows if row["stage"] == "s2"]
        assert all(isinstance(row["same_choice"], bool) for row in s2_rows)
        assert summary["own"]["same_choice"] >= 1
        print("self-test OK: %s" % out)
        return
    if not (args.output and args.model_command and args.model_name):
        parser.error("--output, --model-command and --model-name are required")
    argv = shlex.split(args.model_command, posix=(os.name != "nt"))
    argv = [token[1:-1] if len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'"
            else token for token in argv]
    model = CommandModel(argv, timeout=120, model_name=args.model_name)
    _, summary = run(args.output, model, args.model_name, args.episodes, args.cap,
                     args.output_tokens)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
