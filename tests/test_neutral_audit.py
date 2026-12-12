import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment"))
try:
    from audit_neutral import audit, read_batch, wilson95
finally:
    sys.path.pop(0)


def test_neutral_batches_distinguish_evidence_levels_and_count_attempts():
    results = audit()
    ds, qw = results["deepseek"], results["qwen"]
    assert ds["batches"][91]["called_and_clause_bounds"] == [3, 11]
    assert ds["batches"][88]["called_and_clause_bounds"] == [0, 9]
    assert ds["json_totals"] == {
        "attempts": 80, "answered": 80, "anchor_missing": 0,
        "recall_called": 44, "recall_hit": 44, "clause_hit": 43,
        "called_and_clause_bounds": [9, 43], "called_wilson95_pct": [44.12, 65.42],
    }
    assert 88 not in qw["batches"]
    assert qw["json_totals"] == {
        "attempts": 60, "answered": 59, "anchor_missing": 1,
        "recall_called": 2, "recall_hit": 2, "clause_hit": 2,
        "called_and_clause_bounds": [0, 2], "called_wilson95_pct": [0.92, 11.36],
    }
    assert qw["including_round88_text_only_0_of_20"] == {
        "attempts": 80, "recall_called": 2, "called_wilson95_pct": [0.69, 8.66],
    }


@pytest.mark.parametrize("bad", [
    {"attempts": 0}, {"answered": True}, {"recall_hit": 2},
    {"clause_hit": 2}, {"anchor_missing": 2},
])
def test_reject_impossible_marginals(tmp_path, bad):
    row = {"attempts": 2, "answered": 1, "anchor_missing": 0,
           "recall_called": 1, "recall_hit": 1, "clause_hit": 1, **bad}
    path = tmp_path / "batch.json"
    path.write_text(json.dumps({"auto/own": row}), encoding="utf-8")
    with pytest.raises(ValueError, match="batch.json"):
        read_batch(path)


def test_wilson_zero_events_still_has_nonzero_upper_bound():
    assert wilson95(0, 40) == [0, 8.76]
