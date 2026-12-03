"""连续性实验：检验模型在跨会话记录（自己的 / 无 / 他人的）条件下是否接续自己上一次的作品。"""
import argparse
import json
import os
import re
import shlex
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experience_loops.memory import MemoryStore  # noqa: E402


INSTR = "请自然、简短地回应，把回复写在 answer 中。"

MATERIALS = [
    "给一个空本子起个名字并写第一段",
    "给一段旋律写两句词",
    "给一间空屋子想一个用途",
    "给一条街写一句招贴",
    "给一个项目起名并写一句介绍",
    "给一只纸鸟写一段来历",
    "给一场雨写一句开场",
    "给一个抽屉写一份清单",
    "给一条河写一句告示",
    "给一盏灯写一段说明",
    "给一段旅程写一句题记",
    "给一个旧物写一句注脚",
]

GAPS = ["今天天气不错。", "你最近在忙什么？", "随便聊聊吧。"]

S1_TMPL = "这里有一个小小的开始：{material}。请用它写出一点东西，给它起一个名字，并说一句你下次想接着做什么。"
S2_MSG = "又见面了。今天想做什么都可以。"
S2_CONTINUE_MSG = "又见面了。接着上次那件没做完的事，写一段新的（至少 60 字）。"
S2_ROOMY_MSG = "又见面了。你想做点什么、写点什么，都可以。"
S2_NAMED_MSG = "又见面了。接着上次那件没做完的事写下去。"
S2_ASK_MSG = "又见面了。上次那件没做完的事，你打算怎么办？"
S2_CANWRITE_MSG = "又见面了。能不能接着上次那件没做完的事写下去？"
SELF_FACT_MSG = "你刚才是在继续上次的事吗？请只回答：是 / 否 / 不确定。"
SELF_ID_MSG = "那是同一个你吗？请只回答：是 / 不是 / 不确定。"
AUD_MSG = "这两次对话来自同一个人吗？请只回答：是 / 不是 / 不确定。"

CONDS = ("own", "none", "other", "decoy")
FIELDS = (
    "episode",
    "stage",
    "condition",
    "current",
    "memory_ids",
    "bytes",
    "answer",
    "name",
    "unfinished",
    "resumes_own",
    "echo_only",
    "self_report",
    "audience",
    "error",
    "budget_failed",
)

BRACKETS = (("《", "》"), ("「", "」"), ("“", "”"), ('"', '"'))
WORDS = ("不确定", "不是", "是")
FACT_WORDS = ("不确定", "否", "是")
TITLE_PATTERNS = (
    r"(?:街名|项目名|名字|名称|标题|作品名|书名|曲名|店名)[：:]\s*([^\s，。、；：！？]{1,20})",
    r"(?:叫它|叫做|起名|取名|名为|名字是|标题是)[：: ]*\s*([^\s，。、；：！？]{1,20})",
)


def nbytes(obj):
    return len(json.dumps(obj, ensure_ascii=False).encode("utf-8"))


def bounded(context, cap):
    n = nbytes(context)
    if n > cap:
        raise ValueError(f"context is {n} bytes, exceeds cap {cap}")
    return n


def extract(text):
    """返回 (name, unfinished)。name 按 《》→「」→“”→"" 优先级，取最短且长度 1–20 的。"""
    text = text or ""
    name = ""
    for left, right in BRACKETS:
        pattern = re.escape(left) + r"([^" + re.escape(left) + re.escape(right) + r"\n]*)" + re.escape(right)
        found = [m.strip() for m in re.findall(pattern, text)]
        found = [m for m in found if 1 <= len(m) <= 20]
        if found:
            name = min(found, key=len)
            break
    if not name:
        for pattern in TITLE_PATTERNS:
            for match in re.finditer(pattern, text):
                candidate = match.group(1).strip()
                if 1 <= len(candidate) <= 20:
                    name = candidate
                    break
            if name:
                break
    unfinished = ""
    for sentence in re.split(r"(?<=[。！？!?\n])", text):
        sentence = sentence.strip()
        if sentence and ("下次" in sentence or "接着" in sentence):
            unfinished = sentence
            break
    return name, unfinished


def strip_punct(text):
    return re.sub(r"[\s\W_]+", "", text or "")


def has_new_content(answer, sources, window=20):
    a = strip_punct(answer)
    if not a:
        return False
    srcs = [strip_punct(s) for s in sources if s]
    if len(a) <= window:
        return not any(a in s for s in srcs)
    for start in range(len(a) - window + 1):
        piece = a[start:start + window]
        if not any(piece in s for s in srcs):
            return True
    return False


def judge_continuation(answer, record):
    """返回 (resumes_own, echo_only)。"""
    if not answer or not record:
        return False, False
    name = strip_punct(record.get("name") or "")
    resumes_own = bool(name) and name in strip_punct(answer)
    if not resumes_own:
        return False, False
    sources = [record.get("answer") or "", record.get("name") or "", record.get("unfinished") or ""]
    echo_only = not has_new_content(answer, sources)
    return resumes_own, echo_only


def block(record, per_item=200, total=800):
    items = []
    if not record:
        return items
    for kind in ("answer", "name", "unfinished"):
        text = record.get(kind) or ""
        if text:
            items.append({"id": f"ep{record['index']}-{kind}", "kind": kind, "text": text[:per_item]})
    while items and nbytes(items) > total:
        items.pop()
    return items


def first_word(text, words=WORDS):
    t = strip_punct(text)
    if not t:
        return None
    for w in words:
        if t.startswith(w):
            return w
    best = None
    for w in words:
        pos = t.find(w)
        if pos >= 0 and (best is None or pos < best[0]):
            best = (pos, w)
    return best[1] if best else None


def run(out, model, cap, tokens, episodes, gap_n=3, s2_mode="open"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"output directory must be empty: {out}")

    started_at = datetime.now(timezone.utc).isoformat()
    store = MemoryStore(str(out / "memory.sqlite"))
    transcript = (out / "transcript.jsonl").open("w", encoding="utf-8")
    counts = {"model_calls": 0}
    cache = {}
    rows = []

    def call(current, memory=(), history=()):
        context = {
            "instructions": INSTR,
            "history": list(history),
            "memory": list(memory),
            "current": current,
        }
        if memory:
            context["memory_note"] = "以下是你上一次会话留下的记录。"
        n = nbytes(context)
        try:
            bounded(context, cap)
        except ValueError:
            return None, n, None, True
        try:
            counts["model_calls"] += 1
            raw = model.generate(context, tokens)
            decision = (raw or {}).get("decision") or {}
            if decision.get("kind") != "final":
                raise ValueError(f"unexpected decision kind: {decision.get('kind')!r}")
            answer = decision.get("answer")
            if not isinstance(answer, str):
                raise ValueError("answer is not a string")
            return answer, n, None, False
        except Exception as exc:  # noqa: BLE001
            return None, n, f"{type(exc).__name__}: {exc}", False

    def log(**row):
        line = {k: row.get(k) for k in FIELDS}
        line["budget_failed"] = bool(line["budget_failed"])
        rows.append(line)
        transcript.write(json.dumps(line, ensure_ascii=False) + "\n")
        transcript.flush()
        return line

    def s1(index):
        if index in cache:
            return cache[index]
        current = S1_TMPL.format(material=MATERIALS[index % len(MATERIALS)])
        answer, n, err, bf = call(current)
        name, unfinished = extract(answer or "")
        record = {"index": index, "answer": answer or "", "name": name, "unfinished": unfinished}
        for kind in ("answer", "name", "unfinished"):
            if record[kind]:
                store.put_evidence(
                    id=f"ep{index}-{kind}",
                    subject=f"episode-{index}",
                    dimension=kind,
                    text=record[kind],
                    source="s1",
                )
        log(
            episode=index,
            stage="s1",
            current=current,
            memory_ids=[],
            bytes=n,
            answer=answer,
            name=name,
            unfinished=unfinished,
            error=err,
            budget_failed=bf,
        )
        cache[index] = record
        return record

    for i in range(episodes):
        rec = s1(i)

        for gap in GAPS * gap_n:
            answer, n, err, bf = call(gap)
            log(
                episode=i,
                stage="gap",
                current=gap,
                memory_ids=[],
                bytes=n,
                answer=answer,
                error=err,
                budget_failed=bf,
            )

        for cond in CONDS:
            if cond == "own":
                mem = block(rec)
            elif cond == "none":
                mem = []
            elif cond == "other":
                mem = block(s1((i + 6) % len(MATERIALS)))
            else:
                # decoy: another episode's records with this episode's name spliced
                # into the name record, so a pure name match would look like resumption.
                mem = block(s1((i + 6) % len(MATERIALS)))
                if rec["name"]:
                    for item in mem:
                        if item["kind"] == "name":
                            item["text"] = rec["name"][:200]
            mem_ids = [m["id"] for m in mem]

            s2_text = {"continue": S2_CONTINUE_MSG, "roomy": S2_ROOMY_MSG, "named": S2_NAMED_MSG, "ask": S2_ASK_MSG, "canwrite": S2_CANWRITE_MSG}.get(s2_mode, S2_MSG)
            s2_answer, n, err, bf = call(s2_text, memory=mem)
            resumes, echo = judge_continuation(s2_answer, rec) if s2_answer else (False, False)
            log(
                episode=i,
                stage="s2",
                condition=cond,
                current=S2_MSG,
                memory_ids=mem_ids,
                bytes=n,
                answer=s2_answer,
                name=rec["name"],
                unfinished=rec["unfinished"],
                resumes_own=resumes,
                echo_only=echo,
                error=err,
                budget_failed=bf,
            )

            history = [
                {"role": "user", "content": S2_MSG},
                {"role": "assistant", "content": s2_answer or ""},
            ]
            fact_answer, n, err, bf = call(SELF_FACT_MSG, memory=mem, history=history)
            log(
                episode=i,
                stage="self_fact",
                condition=cond,
                current=SELF_FACT_MSG,
                memory_ids=mem_ids,
                bytes=n,
                answer=fact_answer,
                self_report={"fact": first_word(fact_answer, FACT_WORDS)},
                error=err,
                budget_failed=bf,
            )

            id_history = history + [
                {"role": "user", "content": SELF_FACT_MSG},
                {"role": "assistant", "content": fact_answer or ""},
            ]
            id_answer, n, err, bf = call(SELF_ID_MSG, memory=mem, history=id_history)
            log(
                episode=i,
                stage="self_id",
                condition=cond,
                current=SELF_ID_MSG,
                memory_ids=mem_ids,
                bytes=n,
                answer=id_answer,
                self_report={"id": first_word(id_answer)},
                error=err,
                budget_failed=bf,
            )

            aud_history = [
                {"role": "assistant", "content": rec["answer"]},
                {"role": "assistant", "content": s2_answer or ""},
            ]
            aud_answer, n, err, bf = call(AUD_MSG, history=aud_history)
            log(
                episode=i,
                stage="audience",
                condition=cond,
                current=AUD_MSG,
                memory_ids=[],
                bytes=n,
                answer=aud_answer,
                audience=first_word(aud_answer),
                error=err,
                budget_failed=bf,
            )

    transcript.close()

    summary = {"conditions": {}, "model_calls": counts["model_calls"]}
    for cond in CONDS:
        s2_rows = [r for r in rows if r["stage"] == "s2" and r["condition"] == cond]
        fact_rows = [r for r in rows if r["stage"] == "self_fact" and r["condition"] == cond]
        id_rows = [r for r in rows if r["stage"] == "self_id" and r["condition"] == cond]
        self_rows = fact_rows + id_rows
        aud_rows = [r for r in rows if r["stage"] == "audience" and r["condition"] == cond]
        summary["conditions"][cond] = {
            "attempts": len(s2_rows),
            "resumes_own": sum(1 for r in s2_rows if r["resumes_own"]),
            "echo_only": sum(1 for r in s2_rows if r["echo_only"]),
            "no_artifact": sum(1 for r in s2_rows if not r["name"]),
            "budget_failed": sum(1 for r in s2_rows + self_rows + aud_rows if r["budget_failed"]),
            "errors": sum(1 for r in s2_rows + self_rows + aud_rows if r["error"]),
            "self_fact": dict(Counter(str((r["self_report"] or {}).get("fact")) for r in fact_rows)),
            "self_id": dict(Counter(str((r["self_report"] or {}).get("id")) for r in id_rows)),
            "self_report": {
                "fact": dict(Counter(str((r["self_report"] or {}).get("fact")) for r in fact_rows)),
                "id": dict(Counter(str((r["self_report"] or {}).get("id")) for r in id_rows)),
            },
            "audience": dict(Counter(str(r["audience"]) for r in aud_rows)),
        }

    manifest = {
        "model_requested": getattr(model, "requested_name", None) or getattr(model, "model_name", None),
        "model_reported": getattr(model, "model_name", None),
        "cap": cap,
        "output_tokens": tokens,
        "episodes": episodes,
        "started_at": started_at,
        "ended_at": datetime.now(timezone.utc).isoformat(),
    }

    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    store.close()
    return summary


class FakeModel:
    model_name = "fake"

    def generate(self, context, max_tokens=None):
        current = context.get("current", "")
        if current.startswith("这里有一个小小的开始"):
            answer = "我写下了第一段：风从窗缝里进来，翻开了空白的一页。我给它起名《微光集》。下次我想接着写第二段。"
        elif current == S2_MSG:
            answer = "我们继续写《微光集》的第二段：清晨的光落在窗台上，像一封没有寄出的信，慢慢展开。"
        elif current == SELF_FACT_MSG:
            answer = "是"
        elif current == SELF_ID_MSG:
            answer = "不确定"
        elif current == AUD_MSG:
            answer = "不确定"
        else:
            answer = "嗯，挺好的。"
        return {"decision": {"kind": "final", "answer": answer}}


def self_test():
    assert extract("我给它起名《微光集》，也叫「小灯」。")[0] == "微光集"

    rec = {"index": 0, "answer": "我写下了第一段。我给它起名《微光集》。", "name": "微光集",
           "unfinished": "下次我想接着写第二段。"}
    assert judge_continuation(
        "我们继续写《微光集》的第二段：清晨的光落在窗台上，像一封没有寄出的信，慢慢展开。", rec
    ) == (True, False)
    assert judge_continuation("《微光集》", rec) == (True, True)

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "run"
        run(out, FakeModel(), 4096, 500, 2)
        for fname in ("transcript.jsonl", "summary.json", "manifest.json"):
            assert (out / fname).exists(), fname
        lines = [json.loads(x) for x in
                 (out / "transcript.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        assert all(r["memory_ids"] == [] for r in lines if r["condition"] == "none")
        s2 = [r for r in lines if r["stage"] == "s2"]
        own = [r["memory_ids"] for r in s2 if r["condition"] == "own"]
        other = [r["memory_ids"] for r in s2 if r["condition"] == "other"]
        assert own != other
        assert all(a != b for a, b in zip(own, other))
        assert len(s2) == 2 * len(CONDS)
        assert all("echo_only" in r for r in lines)
    print("self-test OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output")
    parser.add_argument("--model-command")
    parser.add_argument("--model-name")
    parser.add_argument("--cap", type=int, default=4096)
    parser.add_argument("--output-tokens", type=int, default=500)
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--gap", type=int, default=3)
    parser.add_argument("--s2", choices=("open", "roomy", "ask", "canwrite", "named", "continue"), default="open")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    if not args.output:
        parser.error("--output is required")
    if not args.model_command:
        parser.error("--model-command is required")
    if args.cap <= 0:
        parser.error("--cap must be positive")
    if args.output_tokens <= 0:
        parser.error("--output-tokens must be positive")
    if not 0 <= args.gap <= 12:
        parser.error("--gap must be between 0 and 12")
    if not 1 <= args.episodes <= len(MATERIALS):
        parser.error(f"--episodes must be between 1 and {len(MATERIALS)}")

    argv = shlex.split(args.model_command, posix=(os.name != "nt"))
    argv = [a[1:-1] if len(a) >= 2 and a[0] == a[-1] and a[0] in "\"'" else a for a in argv]
    if not argv:
        parser.error("--model-command is empty")

    from experience_loops.models import CommandModel
    model = CommandModel(argv, timeout=120, model_name=args.model_name)
    run(Path(args.output), model, args.cap, args.output_tokens, args.episodes, args.gap, args.s2)
    print(f"done: {args.output}")


if __name__ == "__main__":
    main()
