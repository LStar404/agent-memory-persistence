"""Read-only notes preserve recall and never execute an unoffered write."""

from copy import deepcopy
import sqlite3

import pytest

from experience_loops.companion_initiative import initiative_context, run_initiative_turn
from experience_loops.lifespan import _encoded
from experience_loops.models import ScriptedModel
from test_companion_initiative_kernel import history, initial_state, size, stores


CURRENT = {"id": "dialogue-current", "day": 7, "user": "现在接着聊。", "assistant": None}
SCOPE = "case/archive"
ACTION = "readonly/case/turn/0"


def run(root, factory, *, stable=None, cap=4096, options=None):
    return run_initiative_turn(factory, root / "turn", scope=SCOPE, step=0,
        message={"day": 7, "text": "现在接着聊。"}, history=history(), **(stable or stores(root)),
        arm="archive", context_bytes=cap, output_tokens=700, mechanism_only=True,
        action_id=ACTION, context_options=options)


def test_default_context_bytes_stay_unchanged_and_readonly_flag_is_not_actor_visible():
    for arm in ("notes", "archive"):
        args = (CURRENT, history(), initial_state(), arm, [], [], 3, 4096)
        default = initiative_context(*args)
        explicit = initiative_context(*args, allow_review=True)
        assert _encoded(default) == _encoded(explicit)
        readonly, _ = initiative_context(*args, allow_review=False)
        assert "allow_review" not in readonly
        assert [t["name"] for t in readonly["tools"]] == (["recall_events"] if arm == "archive" else [])
        terminal, _ = initiative_context(CURRENT, history(), initial_state(), arm, [], [], 1, 4096, allow_review=False)
        assert terminal["tools"] == []


def test_readonly_can_recall_original_then_reply_without_changing_notes(tmp_path):
    seen = []

    class Script:
        def generate(self, context, max_output_tokens):
            seen.append(deepcopy(context))
            assert [tool["name"] for tool in context["tools"]] == ["recall_events"]
            decision = ({"kind": "tool", "tool": "recall_events", "arguments": {"query": "old-1", "limit": 1}}
                        if not context["tool_receipts"] else {"kind": "final", "answer": "依原文接着说。"})
            return ScriptedModel([decision]).generate(context, max_output_tokens)

    row = run(tmp_path, Script, options={"allow_review": False, "history_start": 3})
    assert row["error"] is None and len(row["calls"]) == 2
    assert seen[0]["recalled"] == [] and seen[1]["recalled"] == [history()[1]]
    assert row["after"] == row["before"] == initial_state()
    assert row["attempts"][0]["receipt"]["status"] == "accepted"


def test_unoffered_review_is_rejected_even_with_valid_arguments_and_citations(tmp_path):
    stable = stores(tmp_path)

    class Script:
        def generate(self, context, max_output_tokens):
            if not context["tool_receipts"]:
                decision = {"kind": "tool", "tool": "review_notes", "arguments": {
                    "base_revision": context["notes"]["revision"], "operation": "replace", "notes": []}}
            else:
                decision = {"kind": "final", "answer": "笔记保持不变。"}
            return ScriptedModel([decision]).generate(context, max_output_tokens)

    row = run(tmp_path, Script, stable=stable, options={"allow_review": False})
    assert row["error"] is None and row["response_text"] is not None
    assert row["after"] == row["before"] == initial_state()
    rejected = row["attempts"][0]
    assert rejected["receipt"] is None and rejected["tool_feedback"]["status"] == "rejected"
    assert rejected["tool_feedback"]["tool"] == "unknown"
    assert "unavailable" in rejected["error"]
    with sqlite3.connect(stable["notes"].path) as db:
        assert db.execute("SELECT COUNT(*) FROM attribution_actions").fetchone()[0] == 0


@pytest.mark.parametrize("invalid", [0, 1, "false", None, [], {}])
def test_invalid_flag_rejects_before_receiving_or_dispatch(tmp_path, invalid):
    stable = stores(tmp_path)

    def forbidden():
        pytest.fail("Invalid allow_review must not dispatch")

    with pytest.raises(ValueError, match="allow_review must be a boolean"):
        initiative_context(CURRENT, history(), initial_state(), "archive", [], [], 3, 4096, allow_review=invalid)
    with pytest.raises(ValueError, match="allow_review must be a boolean"):
        run(tmp_path, forbidden, stable=stable, options={"allow_review": invalid})
    assert stable["conversations"].records(SCOPE) == []
    with pytest.raises(ValueError):
        stable["pending"].read(ACTION)
    assert not (tmp_path / "turn").exists()


def test_budget_uses_the_actual_readonly_tool_menu(tmp_path):
    # Account for the stable current event identifier before choosing the cap.
    import hashlib
    current = {**CURRENT, "id": "dialogue-" + hashlib.sha256(ACTION.encode()).hexdigest()[:12]}
    options = {"history_start": 3, "allow_review": False}
    context, _ = initiative_context(current, history(), initial_state(), "archive", [], [], 3, 4096, **options)
    cap = size(context)
    row = run(tmp_path / "readonly", lambda: ScriptedModel([{"kind": "final", "answer": "继续。"}]), cap=cap, options=options)
    assert not row["budget_failed"] and len(row["calls"]) == 1
    assert size(row["calls"][0]["context"]) == cap

    def forbidden():
        pytest.fail("The longer default menu must not be dispatched at this cap")

    blocked = run(tmp_path / "default", forbidden, cap=cap, options={"history_start": 3})
    assert blocked["budget_failed"] and blocked["calls"] == []
