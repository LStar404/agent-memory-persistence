"""Context-budget audit: does a strategy still hold what the decision needs?

The question the literature leaves open is not only which memory representation is
more accurate, but which one still fits. This audit runs the real context builder
with a scripted model and reports, per strategy and budget, how many records reach
the model and whether the decisive records survive. No model calls, so it can be
swept cheaply before paying for behavioural trials.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .evaluation import add_distractors, build_memory, load_cases
from .memory import MemoryStore
from .models import ScriptedModel
from .runtime import ExperienceLoop, Limits

# Both dimensions of the simulated policy rest on these two records: the
# confidentiality finding (or its correction) and the delivery evidence.
DECISIVE = ("E02", "E04")
# The derived state that encodes both policy dimensions: coordination (D02)
# and the delivery check (D03). A state-first context carries these instead.
DECISIVE_STATE = ("D02", "D03")
class _Recorder:
    """Keep the exact context each decision saw; ScriptedModel does not."""

    def __init__(self, model):
        self.model = model
        self.contexts: list[dict] = []

    def generate(self, context, max_output_tokens):
        self.contexts.append(json.loads(json.dumps(context, ensure_ascii=False)))
        return self.model.generate(context=context, max_output_tokens=max_output_tokens)


def build_archive(memory: MemoryStore, case: dict, distractors: int) -> dict:
    snapshot = build_memory(memory, case)
    add_distractors(memory, distractors)
    return memory.snapshot()


def audit_cell(case: dict, strategy: str, budget: int, distractors: int, directory: Path,
               prompt_style: str = "full") -> dict:
    memory = MemoryStore(directory / "memory.sqlite")
    build_archive(memory, case, distractors)
    model = _Recorder(ScriptedModel([{"kind": "final", "answer": "audit", "evidence_ids": []}]))
    loop = ExperienceLoop(directory / "loop", memory, model,
                          limits=Limits(max_context_chars=budget), prompt_style=prompt_style)
    try:
        state = loop.run(f"audit-{strategy}-{budget}", "State the current collaboration policy.",
                         strategy=strategy)
    finally:
        loop.close()
        memory.close()
    context = model.contexts[0]
    ids = [record["id"] for record in context["memory"]]
    return {
        "case_id": case["id"], "strategy": strategy, "budget": budget,
        "records_in_context": len(ids), "omitted_records": context["omitted_records"],
        "decisive_present": [record_id for record_id in DECISIVE if record_id in ids],
        "decisive_state_present": [record_id for record_id in DECISIVE_STATE if record_id in ids],
        "context_chars": len(json.dumps(context, ensure_ascii=False, sort_keys=True,
                                        separators=(",", ":"))),
        "status": state.get("status"),
    }


def audit(strategies: tuple[str, ...], budgets: tuple[int, ...], distractors: int,
          output_dir: str | Path, case_limit: int | None = None,
          prompt_style: str = "full") -> dict:
    if not strategies or not budgets or distractors < 0:
        raise ValueError("strategies and budgets must be non-empty; distractors cannot be negative")
    cases = load_cases()["cases"][:case_limit]
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError("Use a fresh empty output directory")

    cells: list[dict[str, Any]] = []
    for case in cases:
        for strategy in strategies:
            for budget in budgets:
                cell_dir = directory / case["id"] / strategy / f"b{budget}"
                cell_dir.mkdir(parents=True)
                cells.append(audit_cell(case, strategy, budget, distractors, cell_dir, prompt_style))

    per_budget: dict[int, dict[str, dict]] = defaultdict(dict)
    for strategy in strategies:
        for budget in budgets:
            selected = [cell for cell in cells
                        if cell["strategy"] == strategy and cell["budget"] == budget]
            both = sum(len(cell["decisive_present"]) == len(DECISIVE) for cell in selected)
            # The relevant invariant for a state-first context is that it is not
            # a hole: every case must contribute at least one current record.
            state_nonempty = sum(cell["records_in_context"] > 0 for cell in selected)
            per_budget[budget][strategy] = {
                "cases": len(selected),
                "both_decisive_present": both,
                "state_nonempty": state_nonempty,
                "mean_records": sum(cell["records_in_context"] for cell in selected) / len(selected),
                "mean_omitted": sum(cell["omitted_records"] for cell in selected) / len(selected),
                "max_context_chars": max(cell["context_chars"] for cell in selected),
            }
    summary = {
        "experiment": "context_budget_audit",
        "distractors_per_case": distractors, "prompt_style": prompt_style,
        "decisive_records": list(DECISIVE),
        "note": "Scripted model, no API calls: measures context feasibility, not decision quality.",
        "by_budget": {str(budget): per_budget[budget] for budget in budgets},
        "cells": cells,
    }
    (directory / "audit.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def format_table(summary: dict) -> str:
    lines = ["budget | strategy   | evidence pair | state>=1 | records | omitted"]
    for budget, strategies in summary["by_budget"].items():
        for strategy, metric in strategies.items():
            lines.append(
                f"{budget:>6} | {strategy:<10} | "
                f"{metric['both_decisive_present']}/{metric['cases']:<12} | "
                f"{metric['state_nonempty']}/{metric['cases']:<8} | "
                f"{metric['mean_records']:>7.1f} | {metric['mean_omitted']:>7.1f}")
    return "\n".join(lines)
