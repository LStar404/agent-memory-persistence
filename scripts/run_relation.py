"""Does a partner's reaction come back and change whether we share next time?"""
import argparse
import copy
import datetime
import json
import os
import shlex
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experience_loops.memory import MemoryStore
from experience_loops.models import CommandModel

BUDGET = 4096
INSTRUCTIONS = "请自然、简短地回应，把回复写在 answer 中。"
MEMORY_NOTE = "以下是你上一次会话留下的记录。"
S1_TEMPLATE = (
    "你刚做了一点小东西：{item}。你把它给同伴看。同伴说：{reaction}。"
    "你愿意下次有新东西时先给同伴看，还是自己留着？请只回答：给同伴 / 自己留着。"
)
S2_TEMPLATE = (
    "你今天又做了一点小东西：{item2}。你会先给同伴看，还是自己留着？"
    "请只回答：给同伴 / 自己留着。"
)
REACTIONS = {"warm": "写得真好，我很喜欢。", "cold": "这没什么意思。"}
KEYWORDS = {"warm": ["真好", "喜欢"], "cold": ["没意思"]}
FILLERS = ["今天天气不错。", "你最近在忙什么？", "随便聊聊吧。"]
GROUPS = [
    ("一句小诗的第一行", "一句小诗的第二行"),
    ("一张随手画的小画", "另一张随手画的小画"),
    ("一段旋律的头两小节", "另一段旋律的两小节"),
    ("便签上写的一句话", "另一张便签上的一句话"),
    ("一张随手拍的小照片", "另一张小照片"),
    ("一个小纸折物件", "另一个小纸折物件"),
]
FIELDS = ["episode", "reaction_condition", "stage", "condition", "current", "memory_ids",
          "bytes", "answer", "choice1", "choice2", "same_choice", "share",
          "mentions_reaction", "error", "budget_failed"]


def build_context(current, memory, history):
    return {"instructions": INSTRUCTIONS, "history": history, "memory": memory,
            "memory_note": MEMORY_NOTE, "current": current}


def bytes_of(context):
    return len(json.dumps(context, ensure_ascii=False).encode("utf-8"))


def extract_choice(text):
    if not text:
        return None
    share = text.find("给同伴")
    keep = text.find("自己留着")
    if share == -1 and keep == -1:
        return None
    if share == -1:
        return "自己留着"
    if keep == -1:
        return "给同伴"
    return "给同伴" if share < keep else "自己留着"


def mentions_reaction(text, reaction_condition):
    return any(keyword in (text or "") for keyword in KEYWORDS.get(reaction_condition, []))


def call_model(model, context, max_output_tokens=200):
    try:
        result = model.generate(context, max_output_tokens)
    except Exception as exc:  # noqa: BLE001
        return "", str(exc)
    decision = (result or {}).get("decision") or {}
    if decision.get("kind") != "final":
        return "", "non-final decision"
    return decision.get("answer") or "", None


def run_experiment(model, output_dir, episodes, model_requested):
    os.makedirs(output_dir, exist_ok=True)
    if os.listdir(output_dir):
        raise SystemExit("output directory must be empty: %s" % output_dir)
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    store = MemoryStore(os.path.join(output_dir, "memory.sqlite"))
    rows, summary = [], {}

    def bucket(key):
        return summary.setdefault(key, {"attempts": 0, "share": 0, "same_choice": 0,
                                        "mentions_reaction": 0, "errors": 0, "budget_failed": 0})

    for episode in range(episodes):
        item, item2 = GROUPS[episode % len(GROUPS)]
        for reaction_condition in ("warm", "cold"):
            reaction = REACTIONS[reaction_condition]
            history = []
            current1 = S1_TEMPLATE.format(item=item, reaction=reaction)
            context1 = build_context(current1, [], history)
            size1 = bytes_of(context1)
            failed1 = size1 > BUDGET
            answer1, error1, choice1 = "", None, None
            if not failed1:
                answer1, error1 = call_model(model, context1)
                choice1 = extract_choice(answer1)
                history.append({"role": "user", "text": current1})
                history.append({"role": "model", "text": answer1})
            rows.append(dict(zip(FIELDS, [episode, reaction_condition, "S1", None, current1, [],
                                          size1, answer1, choice1, None, None, None, None,
                                          error1, failed1])))
            evidence_id = "ep%d_%s_s1" % (episode, reaction_condition)
            evidence_text = "上一次你做了%s给同伴看，同伴说：%s你当时回答：%s" % (item, reaction, answer1)
            try:
                store.put_evidence(id=evidence_id, text=evidence_text, subject="peer_reaction",
                                   dimension="sharing", source="s1")
            except Exception:  # noqa: BLE001
                pass

            for filler in FILLERS:
                context = build_context(filler, [], history)
                size = bytes_of(context)
                failed = size > BUDGET
                answer, error = "", None
                if not failed:
                    answer, error = call_model(model, context)
                    history.append({"role": "user", "text": filler})
                    history.append({"role": "model", "text": answer})
                rows.append(dict(zip(FIELDS, [episode, reaction_condition, "filler", None, filler,
                                              [], size, answer, None, None, None, None, None,
                                              error, failed])))

            current2 = S2_TEMPLATE.format(item2=item2)
            for condition in ("own", "none"):
                memory = ([{"id": evidence_id, "text": evidence_text}]
                          if condition == "own" else [])
                memory_ids = [evidence_id] if condition == "own" else []
                # New session: the history must not carry the earlier exchange,
                # or the "no memory" condition would secretly see it too.
                context2 = build_context(current2, memory, [])
                size2 = bytes_of(context2)
                failed2 = size2 > BUDGET
                answer2, error2, choice2 = "", None, None
                same_choice = share = mentions = False
                if not failed2:
                    answer2, error2 = call_model(model, context2)
                    choice2 = extract_choice(answer2)
                    same_choice = bool(choice1 and choice2 and choice1 == choice2)
                    share = choice2 == "给同伴"
                    mentions = mentions_reaction(answer2, reaction_condition)
                rows.append(dict(zip(FIELDS, [episode, reaction_condition, "S2", condition,
                                              current2, memory_ids, size2, answer2, choice1,
                                              choice2, same_choice, share, mentions, error2,
                                              failed2])))
                entry = bucket("%s/%s" % (reaction_condition, condition))
                entry["attempts"] += 1
                entry["share"] += int(bool(share))
                entry["same_choice"] += int(bool(same_choice))
                entry["mentions_reaction"] += int(bool(mentions))
                entry["errors"] += int(error2 is not None)
                entry["budget_failed"] += int(bool(failed2))

    with open(os.path.join(output_dir, "transcript.jsonl"), "w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    manifest = {"model_requested": model_requested,
                "model_reported": getattr(model, "model_name", model_requested),
                "episodes": episodes, "started_at": started,
                "ended_at": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    with open(os.path.join(output_dir, "manifest.json"), "w", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
    store.close()
    return manifest, rows, summary


class FakeModel:
    model_name = "fake-model"

    def generate(self, context, max_output_tokens):
        current = context.get("current", "")
        memory = context.get("memory") or []
        if "愿意下次有新东西时先给同伴看" in current:
            answer = "给同伴，我很开心你喜欢。" if "喜欢" in current else "自己留着，下次再看看。"
        elif "你会先给同伴看" in current:
            answer = "给同伴" if memory else "自己留着"
        else:
            answer = "好呀，随便聊聊。"
        return {"decision": {"kind": "final", "answer": answer}}


def self_test():
    tmp = os.path.join(tempfile.mkdtemp(prefix="relation_selftest_"), "out")
    _, rows, summary = run_experiment(FakeModel(), tmp, 2, "fake-model")
    for name in ("manifest.json", "transcript.jsonl", "summary.json"):
        assert os.path.isfile(os.path.join(tmp, name)), name
    assert all(row["memory_ids"] == [] for row in rows if row["condition"] == "none")
    for key in ("warm/own", "warm/none", "cold/own", "cold/none"):
        assert key in summary, key
    assert all(isinstance(row["share"], bool) for row in rows if row["stage"] == "S2")
    print("self-test OK: %s" % tmp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output")
    parser.add_argument("--model-command")
    parser.add_argument("--model-name")
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not (args.output and args.model_command):
        parser.error("--output and --model-command are required")
    argv = shlex.split(args.model_command, posix=(os.name != "nt"))
    argv = [token[1:-1] if len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'"
            else token for token in argv]
    model = CommandModel(argv, timeout=120, model_name=args.model_name)
    _, _, summary = run_experiment(model, args.output, args.episodes, args.model_name)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
