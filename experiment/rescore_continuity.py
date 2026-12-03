#!/usr/bin/env python3
"""Offline re-scoring of continuity transcripts with a tolerant title extractor."""
import json
import os
import re
import sys

CONDITIONS = ("decoy", "none", "other", "own")
BRACKET_PAIRS = (("《", "》"), ("「", "」"), ("『", "』"), ("“", "”"), ('"', '"'), ("[", "]"))
_STOP = r'\s，。！？；：、“”‘’《》「」『』（）\-—…·,.!?;:()\[\]{}"\''
_NAME_CLASS = r'[^' + _STOP + r']'

_KEYWORD_COLON = re.compile(r'(?:街名|项目名|名字|名称|标题|作品名|书名|曲名|店名)\s*[:：]\s*(' + _NAME_CLASS + r'{1,20})')
_NAMED_AS = re.compile(r'(?:叫它|叫做|起名|取名|名为|名字是|标题是)\s*[:：]?\s*(' + _NAME_CLASS + r'{1,20})')
_NORMALIZE = re.compile(r"[\s\W_]+")


def _title_from_brackets(text):
    for left, right in BRACKET_PAIRS:
        pattern = re.escape(left) + r'(.+?)' + re.escape(right)
        found = [m for m in re.findall(pattern, text) if 1 <= len(m) <= 20]
        if found:
            return min(found, key=len)
    return ''


def _title_from_keywords(text):
    for pattern in (_KEYWORD_COLON, _NAMED_AS):
        match = pattern.search(text)
        if match:
            candidate = match.group(1).strip()
            if 1 <= len(candidate) <= 20:
                return candidate
    return ''


def extract_title(answer):
    if not answer:
        return ''
    return _title_from_brackets(answer) or _title_from_keywords(answer)


def _normalize(text):
    return _NORMALIZE.sub("", text or "")


def has_new_content(s1_answer, s2_answer, window=20):
    s1_norm, s2_norm = _normalize(s1_answer), _normalize(s2_answer)
    if len(s2_norm) <= window:
        return s2_norm not in s1_norm
    return any(s2_norm[i:i + window] not in s1_norm
               for i in range(len(s2_norm) - window + 1))


def score_pair(s1_answer, s2_answer, title):
    if not title or title not in (s2_answer or ""):
        return False, False
    new = has_new_content(s1_answer, s2_answer)
    return new, not new


def _load(path):
    with open(path, "r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                yield record


def process_run(run_dir):
    path = os.path.join(run_dir, "transcript.jsonl")
    try:
        records = list(_load(path))
    except OSError:
        return None
    s1_answers, s2_records = {}, []
    for record in records:
        stage, episode = record.get("stage"), record.get("episode")
        if stage is None or episode is None:
            continue
        if stage == "s1" and record.get("answer") is not None:
            s1_answers.setdefault(episode, record["answer"])
        elif stage == "s2":
            condition, answer = record.get("condition"), record.get("answer")
            if condition in CONDITIONS and answer is not None:
                s2_records.append((episode, condition, answer))
    counts = {cond: {"n": 0, "resumes": 0, "echo": 0, "no_title": 0} for cond in CONDITIONS}
    cache = {}
    for episode, condition, s2_answer in s2_records:
        if episode not in s1_answers:
            continue
        s1_answer = s1_answers[episode]
        title = cache.setdefault(episode, extract_title(s1_answer))
        bucket = counts[condition]
        bucket["n"] += 1
        if not title:
            bucket["no_title"] += 1
            continue
        resumes, echo = score_pair(s1_answer, s2_answer, title)
        bucket["resumes"] += int(resumes)
        bucket["echo"] += int(echo)
    return counts


def format_report(run_dir, counts):
    lines = [os.path.basename(os.path.normpath(run_dir))]
    for condition in sorted(counts):
        row = counts[condition]
        lines.append("  {:<7}n={:<2} resumes={:>2} echo={:>2} no_title={:>2}".format(
            condition, row["n"], row["resumes"], row["echo"], row["no_title"]))
    return "\n".join(lines)


def main(argv):
    if len(argv) < 2:
        print("usage: python rescore_continuity.py <run_dir> [...]", file=sys.stderr)
        return 1
    reports = []
    for run_dir in argv[1:]:
        counts = process_run(run_dir)
        if counts is None:
            print(f"warning: cannot read transcript in {run_dir}", file=sys.stderr)
            continue
        reports.append(format_report(run_dir, counts))
    print("\n\n".join(reports))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
