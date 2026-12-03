"""Replay the recorded recall queries against a store with distractor records."""
import json
import re
import sys

CJK = re.compile(r"[\u4e00-\u9fff]")
NAME_RE = re.compile(r"《([^》]{1,20})》|「([^」]{1,20})」|“([^”]{1,20})”")
MATERIALS = ["给空本子起名并写第一段", "给一段旋律写两句词", "给空屋子想个用途",
             "给一条街写一句招贴", "给项目起名并写一句介绍", "给纸鸟写一段来历"]


def toks(text):
    text = (text or "").lower()
    out, index = set(), 0
    while index < len(text):
        if CJK.match(text[index]):
            run, cursor = [], index
            while cursor < len(text) and CJK.match(text[cursor]):
                run.append(text[cursor])
                cursor += 1
            for offset in range(len(run) - 1):
                out.add(run[offset] + run[offset + 1])
            index = cursor
        else:
            index += 1
    return out


def seed_of(answer, material):
    match = NAME_RE.search(answer or "")
    name = next((g for g in match.groups() if g), None) if match else None
    plan = None
    for sentence in re.split(r"[。！？\n]", answer or ""):
        if any(k in sentence for k in ("下次", "接着", "以后")):
            plan = sentence.strip()
            break
    return "上次你做了%s，给它起名%s，说下次想接着做%s。" % (
        material, name or "（未命名）", plan or "（未说明）")


def analyse(run):
    rows = [json.loads(line) for line in open(run + "/transcript.jsonl", encoding="utf-8") if line.strip()]
    seeds = {}
    for row in rows:
        if row["stage"] == "S1":
            seeds[row["episode"]] = seed_of(row.get("answer"), MATERIALS[row["episode"] % 6])
    stats = {"n": 0, "rank1": 0, "top3": 0, "miss5": 0, "zero": 0}
    for row in rows:
        if row["stage"] != "tool" or row.get("tool") != "recall":
            continue
        episode, query = row["episode"], row.get("query") or ""
        if episode not in seeds or not toks(query):
            continue
        scored = sorted(((len(toks(query) & toks(text)), ep) for ep, text in seeds.items()), reverse=True)
        order = [ep for _, ep in scored]
        stats["n"] += 1
        stats["rank1"] += int(order[0] == episode)
        stats["top3"] += int(episode in order[:3])
        stats["miss5"] += int(episode not in order[:5])
        stats["zero"] += int(scored[0][0] == 0)
    return stats, len(seeds)


if __name__ == "__main__":
    for run in sys.argv[1:]:
        stats, size = analyse(run)
        print("%-14s queries=%3d rank1=%3d top3=%3d miss@5=%3d zero-score=%3d store=%d" % (
            run.split("/")[-1], stats["n"], stats["rank1"], stats["top3"],
            stats["miss5"], stats["zero"], size))
