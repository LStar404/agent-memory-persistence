"""Recompute auto/own marginals for rounds 87, 88, 90 and 91 without model calls."""

import json
from math import sqrt
from pathlib import Path
from statistics import NormalDist


SUMMARIES = Path(__file__).resolve().parent / "summaries"
BATCHES = {87: "neutral", 88: "neutral3", 90: "night", 91: "day2"}
FIELDS = ("attempts", "answered", "anchor_missing", "recall_called", "recall_hit", "clause_hit")


def wilson95(k, n):
    """Two-sided 95% Wilson score interval, in percentage points."""
    if not 0 <= k <= n or n == 0:
        raise ValueError("Expected 0 <= k <= n and n > 0")
    z = NormalDist().inv_cdf(0.975)
    center = k + z**2 / 2
    radius = z * sqrt(k * (1 - k / n) + z**2 / 4)
    return [round(100 * x / (n + z**2), 2) for x in (center - radius, center + radius)]


def read_batch(path):
    row = json.loads(path.read_text(encoding="utf-8-sig"))["auto/own"]
    counts = {key: row[key] for key in FIELDS}
    n = counts["attempts"]
    if any(type(v) is not int for v in counts.values()) or n <= 0 or not all(
        0 <= v <= n for v in counts.values()
    ):
        raise ValueError(f"{path.name}: invalid episode counts")
    calls, clauses = counts["recall_called"], counts["clause_hit"]
    if counts["recall_hit"] > calls or clauses > min(counts["answered"], n - counts["anchor_missing"]):
        raise ValueError(f"{path.name}: inconsistent episode counts")
    # Marginals only. The same episode can appear in both sets, either set or neither.
    counts["called_and_clause_bounds"] = [max(0, calls + clauses - n), min(calls, clauses)]
    return counts


def audit(summaries=SUMMARIES):
    report = {}
    for model, suffix in (("deepseek", "ds"), ("qwen", "qw")):
        batches = {}
        for number, tag in BATCHES.items():
            path = summaries / f"{tag}-{suffix}.json"
            if number == 88 and suffix == "qw" and not path.exists():
                continue  # Only the narrative reports 0/20. Keep it out of the JSON subtotal.
            batches[number] = read_batch(path)
        totals = {key: sum(row[key] for row in batches.values()) for key in FIELDS}
        totals["called_and_clause_bounds"] = [
            sum(row["called_and_clause_bounds"][i] for row in batches.values()) for i in (0, 1)
        ]
        k, n = totals["recall_called"], totals["attempts"]
        totals["called_wilson95_pct"] = wilson95(k, n)
        report[model] = {"batches": batches, "json_totals": totals}
        if 88 not in batches:
            report[model]["including_round88_text_only_0_of_20"] = {
                "recall_called": k, "attempts": n + 20,
                "called_wilson95_pct": wilson95(k, n + 20),
            }
    return report


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
