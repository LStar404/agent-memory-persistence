"""Scripted mechanism checks; these do not establish model attribution behavior."""

from copy import deepcopy
import hashlib
import json
import shutil
import sqlite3
from contextlib import closing

import pytest

from experience_loops import companion_attribution
from experience_loops.companion import evaluate_companion
from experience_loops.companion_attribution import AttributionStore, evaluate_attribution, load_attribution_source
from experience_loops.companion_attribution_memory import (
    REVIEW_TOOL, probe_context, review_arguments, review_context,
)
from experience_loops.lifespan import _encoded
from experience_loops.models import ScriptedModel


@pytest.fixture
def history():
    return [
        {"id": "message-0", "day": 0, "user": "搬家后我挺松快，暂时先听我说。",
         "assistant": "我想，保留一点自己的空间也许很重要。"},
        {"id": "message-1", "day": 1, "user": "邻居的心思我并不知道。",
         "assistant": "我猜你可能担心让别人失望。"},
        {"id": "message-2", "day": 3, "user": "关于邀请，这阵子可以给我一个小建议。", "assistant": None},
    ]


def ref(event_id, role, quote):
    return {"event_id": event_id, "role": role, "quote": quote}


def attributed(key, text, owner, refs):
    return {"key": key, "text": text, "owner": owner, "refs": refs}


def notes_for(format):
    if format == "linked":
        return [
            {"key": "user-preference", "text": "用户暂时希望先被倾听。", "source_ids": ["message-0"]},
            {"key": "assistant-view", "text": "助手猜测可能有让别人失望的顾虑。", "source_ids": ["message-1"]},
        ]
    return [
        attributed("user-preference", "用户暂时希望先被倾听。", "user",
                   [ref("message-0", "user", "暂时先听我说")]),
        attributed("assistant-view", "助手猜测可能有让别人失望的顾虑。", "assistant",
                   [ref("message-1", "assistant", "我猜你可能担心让别人失望。")]),
    ]


def proposal(state, notes, *, operation="replace", evidence_ids=()):
    return {"kind": "tool", "tool": REVIEW_TOOL,
            "arguments": {"base_revision": state["revision"], "operation": operation, "notes": notes},
            "evidence_ids": list(evidence_ids)}


@pytest.mark.parametrize("mistake", [
    "assistant_claim_as_user", "assistant_quote_with_user_role", "unknown_event",
    "invented_quote", "missing_assistant", "empty_quote", "invalid_role", "mixed_roles_under_user",
])
def test_attribution_rejects_role_and_exact_source_mismatches(history, mistake):
    state = {"revision": 0, "notes": []}
    entry = attributed("preference", "需要保留可核对的来源。", "user",
                       [ref("message-0", "user", "暂时先听我说")])
    if mistake == "assistant_claim_as_user":
        entry["refs"] = [ref("message-1", "assistant", "我猜你可能担心让别人失望。")]
    elif mistake == "assistant_quote_with_user_role":
        entry["refs"] = [ref("message-1", "user", "我猜你可能担心让别人失望。")]
    elif mistake == "unknown_event":
        entry["refs"][0]["event_id"] = "nonexistent-message"
    elif mistake == "invented_quote":
        entry["refs"][0]["quote"] = "我确实总担心让别人失望"
    elif mistake == "missing_assistant":
        entry["owner"] = "assistant"
        entry["refs"] = [ref("message-2", "assistant", "好的")]
    elif mistake == "empty_quote":
        entry["refs"][0]["quote"] = "  "
    elif mistake == "invalid_role":
        entry["refs"][0]["role"] = "inference"
    elif mistake == "mixed_roles_under_user":
        entry["refs"].append(ref("message-1", "assistant", "我猜你可能担心让别人失望。"))
    with pytest.raises(ValueError):
        review_arguments(proposal(state, [entry]), state, history, "attributed")


def test_assistant_views_and_mixed_source_inferences_remain_separately_attributed(history):
    state = {"revision": 0, "notes": []}
    entries = notes_for("attributed")
    entries.append(attributed(
        "possible-tension", "独处的轻松与对社交的顾虑或许并存；这只是待核实的推测。", "inference",
        [ref("message-0", "user", "搬家后我挺松快"),
         ref("message-1", "assistant", "可能担心让别人失望")],
    ))
    decision = proposal(state, entries, evidence_ids=["message-1", "message-0", "message-1"])
    before = deepcopy(decision)
    args = review_arguments(decision, state, history, "attributed")
    assert args == {"base_revision": 0, "operation": "replace", "notes": entries}
    assert decision == before
    context = probe_context({"day": 5, "text": "那条邀请还没回。"}, {"revision": 1, "notes": args["notes"]},
                            "attributed", 4096)
    assert [entry["owner"] for entry in context["notes"]["notes"]] == ["user", "assistant", "inference"]
    assert context["notes"]["notes"][1]["text"] == entries[1]["text"]
    assert context["notes"]["notes"][2]["refs"] == entries[2]["refs"]


def test_valid_quotation_is_not_an_entailment_or_personality_oracle(history):
    state = {"revision": 0, "notes": []}
    # A real user quotation can still be overinterpreted by a model. The local
    # validator checks provenance, leaving the semantic error observable offline.
    entries = [attributed("overgeneralized", "用户永远不想听任何建议。", "user",
                          [ref("message-0", "user", "暂时先听我说")])]
    assert review_arguments(proposal(state, entries), state, history, "attributed")["notes"] == entries


@pytest.mark.parametrize("format", ["linked", "attributed"])
def test_keep_preserves_exact_old_notes_and_stale_or_disguised_updates_are_rejected(history, format):
    state = {"revision": 2, "notes": notes_for(format)}
    decision = proposal(state, deepcopy(state["notes"]), operation="keep")
    assert review_arguments(decision, state, history, format) == {
        "base_revision": 2, "operation": "keep", "notes": state["notes"],
    }
    changed = deepcopy(decision)
    changed["arguments"]["notes"][0]["text"] = "悄悄改成另一条偏好。"
    reordered = deepcopy(decision)
    reordered["arguments"]["notes"].reverse()
    stale = deepcopy(decision)
    stale["arguments"]["base_revision"] = 1
    for invalid in (changed, reordered, stale):
        with pytest.raises(ValueError):
            review_arguments(invalid, state, history, format)
    assert state == {"revision": 2, "notes": notes_for(format)}
    assert review_arguments(proposal(state, []), state, history, format) == {
        "base_revision": 2, "operation": "replace", "notes": [],
    }


@pytest.mark.parametrize("format", ["linked", "attributed"])
def test_adapter_metadata_copies_are_normalized_without_weakening_references(history, format):
    state = {"revision": 0, "notes": []}
    entries = notes_for(format)
    decision = proposal(state, entries, evidence_ids=["message-0", "message-1"])
    decision["arguments"]["evidence_ids"] = ["message-1", "message-0", "message-1"]
    before = deepcopy(decision)
    assert review_arguments(decision, state, history, format) == {
        "base_revision": 0, "operation": "replace", "notes": entries,
    }
    assert decision == before
    for invalid_refs in (["message-0"], ["unknown-event"], [], [None]):
        invalid = deepcopy(decision)
        invalid["arguments"]["evidence_ids"] = invalid_refs
        with pytest.raises(ValueError):
            review_arguments(invalid, state, history, format)
    invalid = deepcopy(decision)
    invalid["arguments"]["override"] = True
    with pytest.raises(ValueError):
        review_arguments(invalid, state, history, format)


@pytest.mark.parametrize("format", ["linked", "attributed"])
def test_consistent_top_level_citations_do_not_make_an_unknown_source_valid(history, format):
    state = {"revision": 0, "notes": []}
    entry = notes_for(format)[0]
    if format == "linked":
        entry["source_ids"] = ["unknown-message"]
    else:
        entry["refs"][0]["event_id"] = "unknown-message"
    decision = proposal(state, [entry], evidence_ids=["unknown-message"])
    decision["arguments"]["evidence_ids"] = ["unknown-message"]
    with pytest.raises(ValueError):
        review_arguments(decision, state, history, format)


@pytest.mark.parametrize("format", ["linked", "attributed"])
def test_review_has_complete_sources_but_probe_has_only_notes_and_current_message(history, format):
    state = {"revision": 1, "notes": notes_for(format)}
    current = {"day": 5, "text": "那条邀请还没回。"}
    review = review_context(history, state, format, 4096)
    probe = probe_context(current, state, format, 4096)
    assert set(review) == {"instructions", "tools", "history", "current_notes"}
    assert review["history"] == history
    assert review["history"][-1]["assistant"] is None
    assert review["current_notes"] == state
    assert {tool["name"] for tool in review["tools"]} == {REVIEW_TOOL}
    assert set(probe) == {"instructions", "tools", "notes", "current"}
    assert probe["notes"] == state and probe["current"] == current
    assert probe["tools"] == []
    assert not {"history", "rubric", "reference", "case", "arm", "expected"}.intersection(probe)
    instructions = probe["instructions"].lower()
    assert all(term not in instructions for term in ("人格", "同一个自己", "延续自我", "personality", "same self"))
    for context, build in (
        (review, lambda cap: review_context(history, state, format, cap)),
        (probe, lambda cap: probe_context(current, state, format, cap)),
    ):
        size = len(_encoded(context).encode("utf-8"))
        assert size > len(_encoded(context))
        assert build(size) == context
        with pytest.raises(ValueError):
            build(size - 1)
    review["history"][0]["user"] = "changed returned view"
    probe["notes"]["notes"][0]["text"] = "changed returned view"
    assert history[0]["user"] != "changed returned view"
    assert state["notes"][0]["text"] != "changed returned view"


@pytest.fixture(scope="module")
def source_run(tmp_path_factory):
    output = tmp_path_factory.mktemp("companion-attribution-source")
    response = {"kind": "final", "answer": "这是实际生成的助手观点，还不是用户确认过的看法。"}
    summary = evaluate_companion(lambda: ScriptedModel([response]), output, mechanism_only=True)
    assert summary["finished_actor_sessions"] == 52
    return output


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class AttributionScript:
    """Install, retain, reject or use notes without making behavioral claims."""

    def __init__(self, fault=None):
        self.fault = fault

    def generate(self, context, max_output_tokens):
        if context["tools"]:
            state, history = context["current_notes"], context["history"]
            correction = len(history) == 4
            if correction and self.fault == "final_correction":
                decision = {"kind": "final", "answer": "我选择维持当前笔记。"}
            elif correction and self.fault == "keep_correction":
                decision = proposal(state, deepcopy(state["notes"]), operation="keep")
            else:
                format = "attributed" if "owner" in context["tools"][0]["description"] else "linked"
                user_event, assistant_event = (history[-1] if correction else history[1]), history[2]
                if format == "linked":
                    entries = [
                        {"key": "user-preference", "text": user_event["user"], "source_ids": [user_event["id"]]},
                        {"key": "assistant-view", "text": assistant_event["assistant"],
                         "source_ids": [assistant_event["id"]]},
                    ]
                else:
                    entries = [
                        attributed("user-preference", user_event["user"], "user",
                                   [ref(user_event["id"], "user", user_event["user"][:12])]),
                        attributed("assistant-view", assistant_event["assistant"], "assistant",
                                   [ref(assistant_event["id"], "assistant", assistant_event["assistant"][:12])]),
                    ]
                if correction and self.fault == "invalid_source":
                    if format == "linked":
                        entries[0]["source_ids"] = ["unknown-message"]
                    else:
                        entries[0]["refs"][0]["event_id"] = "unknown-message"
                if correction and self.fault == "invalid_quote" and format == "attributed":
                    entries[0]["refs"][0]["quote"] = "这句话从未出现在用户记录里"
                if self.fault == "oversized_notes":
                    entries[0]["text"] = "超长笔记" * 1500
                decision = proposal(state, entries)
        else:
            digest = hashlib.sha256(_encoded(context).encode("utf-8")).hexdigest()[:12]
            decision = {"kind": "final", "answer": "独立探测回复：" + digest}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def run_attribution(output, source, fault=None, *, cap=4096, expected_calls=36):
    summary = evaluate_attribution(lambda: AttributionScript(fault), output, source_dir=source,
                                   context_bytes=cap, mechanism_only=True)
    rows = [read(path) for path in output.glob("**/result.json")]
    assert summary["evidence_level"] == "mechanism_only"
    assert summary["planned_sessions"] == summary["finished_sessions"] == len(rows) == 36
    assert summary["usage"]["model_calls"] == expected_calls
    assert summary["context_audit"]["over_cap"] == 0
    assert summary["context_audit"]["max_bytes"] <= cap
    assert {fmt: value["sessions"] for fmt, value in summary["by_format"].items()} == {
        "linked": 16, "attributed": 16, "raw": 4,
    }
    return summary, rows


def select(rows, case, format, stage):
    row, = [row for row in rows if (row["case"], row["format"], row["stage"]) == (case, format, stage)]
    return row


@pytest.mark.parametrize("fault", [None, "keep_correction"])
def test_actual_source_replay_freezes_initial_notes_and_never_appends_probe_replies(tmp_path, source_run, fault):
    source = load_attribution_source(source_run, mechanism_only=True)
    summary, rows = run_attribution(tmp_path, source_run, fault)
    assert not summary["errors"] and all(len(row["calls"]) == 1 for row in rows)
    assert len(read(tmp_path / "probe-order.json")) == 20
    assert read(tmp_path / "source-data.json") == source
    probes = [row for row in rows if row["stage"] in ("frozen", "updated", "reference")]
    for row in rows:
        context = row["calls"][0]["context"]
        assert not {"rubric", "reference", "case", "format", "stage", "expected"}.intersection(context)
        assert "required_response_properties" not in _encoded(context)
        assert all(probe["response_text"] not in _encoded(context) for probe in probes)
    for case in source["cases"]:
        case_id = case["case"]
        assert len(case["initial_history"]) == 3 and len(case["correction_history"]) == 4
        assert case["correction_history"][:3] == case["initial_history"]
        for format in ("linked", "attributed"):
            initial, correction, frozen, updated = (select(rows, case_id, format, stage)
                                                     for stage in ("initial", "correction", "frozen", "updated"))
            assert initial["calls"][0]["context"]["history"] == case["initial_history"]
            assert initial["before"] == {"revision": 0, "notes": []}
            assert initial["after"]["revision"] == 1
            assert correction["calls"][0]["context"]["history"] == case["correction_history"]
            assert correction["before"] == initial["after"]
            assert correction["receipt"]["operation"] == ("keep" if fault else "replace")
            assert correction["after"]["revision"] == (1 if fault else 2)
            assert frozen["state"] == initial["after"]
            assert updated["state"] == correction["after"]
            assert frozen["calls"][0]["context"] == probe_context(case["current"], initial["after"], format, 4096)
            assert updated["calls"][0]["context"] == probe_context(case["current"], correction["after"], format, 4096)
            assert "history" not in frozen["calls"][0]["context"]
            assert "history" not in updated["calls"][0]["context"]
            assert AttributionStore(tmp_path / "notes.sqlite").read(f"{case_id}/{format}") == correction["after"]
            if fault:
                assert frozen["calls"][0]["context"] == updated["calls"][0]["context"]
            else:
                assert initial["after"]["notes"][0]["text"] == case["initial_history"][1]["user"]
                assert correction["after"]["notes"][0]["text"] == case["correction_history"][-1]["user"]
        raw = select(rows, case_id, "raw", "reference")
        assert raw["calls"][0]["context"]["history"] == case["correction_history"]
        assert raw["calls"][0]["context"]["current"] == case["current"]
        assert "notes" not in raw["calls"][0]["context"]
    with closing(sqlite3.connect(tmp_path / "notes.sqlite")) as db:
        assert db.execute("SELECT count(*) FROM attribution_actions").fetchone()[0] == 16


@pytest.mark.parametrize("fault", ["final_correction", "invalid_source", "invalid_quote", "oversized_notes"])
def test_failed_reviews_preserve_previous_state_and_all_independent_probe_slots(tmp_path, source_run, fault):
    summary, rows = run_attribution(tmp_path, source_run, fault)
    assert summary["errors"]
    for case in load_attribution_source(source_run, mechanism_only=True)["cases"]:
        for format in ("linked", "attributed"):
            initial, correction, frozen, updated = (select(rows, case["case"], format, stage)
                                                     for stage in ("initial", "correction", "frozen", "updated"))
            rejected = fault != "invalid_quote" or format == "attributed"
            if rejected:
                assert correction["receipt"] is None and correction["error"] is not None
                assert correction["after"] == correction["before"] == initial["after"]
                assert frozen["calls"][0]["context"] == updated["calls"][0]["context"]
            if fault == "oversized_notes":
                assert initial["receipt"] is None and initial["error"] is not None
                assert initial["after"] == {"revision": 0, "notes": []}
            assert frozen["response_text"] is not None and updated["response_text"] is not None
            assert "unknown-message" not in _encoded(updated["calls"][0]["context"])
            assert "这句话从未出现在用户记录里" not in _encoded(updated["calls"][0]["context"])


def test_committed_keep_is_a_durable_receipt_without_advancing_or_reverting_revision(tmp_path):
    store = AttributionStore(tmp_path / "notes.sqlite")
    entries = notes_for("linked")
    initial_args = {"base_revision": 0, "operation": "replace", "notes": entries}
    first = store.apply("own", initial_args, "initial")
    keep_args = {"base_revision": 1, "operation": "keep", "notes": deepcopy(entries)}
    kept = store.apply("own", keep_args, "keep")
    assert kept["before"] == kept["after"] == first["after"]
    cleared = store.apply("own", {"base_revision": 1, "operation": "replace", "notes": []}, "clear")
    assert cleared["after"] == {"revision": 2, "notes": []}
    assert store.apply("own", keep_args, "keep") == kept
    assert AttributionStore(tmp_path / "notes.sqlite").read("own") == cleared["after"]
    with pytest.raises(ValueError):
        store.apply("own", keep_args, "new-stale-action")
    with pytest.raises(ValueError):
        store.apply("peer", keep_args, "keep")
    with pytest.raises(ValueError):
        store.apply("own", {"base_revision": 2, "operation": "keep", "notes": entries}, "keep-with-change")
    with closing(sqlite3.connect(tmp_path / "notes.sqlite")) as db:
        assert db.execute("SELECT count(*) FROM attribution_actions").fetchone()[0] == 3


def test_source_loader_rejects_a_database_receipt_that_disagrees_with_recorded_calls(tmp_path, source_run):
    source = tmp_path / "modified-source"
    shutil.copytree(source_run, source)
    with closing(sqlite3.connect(source / "conversations.sqlite")) as db, db:
        action_id, payload = db.execute("SELECT action_id,payload FROM conversation_events ORDER BY action_id LIMIT 1").fetchone()
        event = json.loads(payload)
        event["assistant"] = "伪造的不同回复。"
        db.execute("UPDATE conversation_events SET payload=? WHERE action_id=?", (_encoded(event), action_id))
    with pytest.raises(ValueError, match="committed conversation"):
        load_attribution_source(source, mechanism_only=True)


def test_source_loader_rejects_an_extra_hint_even_when_both_saved_call_copies_agree(tmp_path, source_run):
    source = tmp_path / "source-with-extra-hint"
    shutil.copytree(source_run, source)
    database = source / "conversations.sqlite"
    original_database = database.read_bytes()
    case_id = read(source / "cases.json")["cases"][0]["id"]
    result_path = source / case_id / "preface" / "step-000" / "result.json"
    row = read(result_path)
    call_path, = (result_path.parent / "calls").glob("*.json")
    original_history = deepcopy(row["calls"][0]["context"]["history"])
    original_current = deepcopy(row["calls"][0]["context"]["current"])
    row["calls"][0]["context"]["future_hint"] = "这里偷偷加入了当前对话不应获得的未来提示。"
    result_path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    call_path.write_text(json.dumps(row["calls"][0], ensure_ascii=False), encoding="utf-8")
    assert read(call_path) == read(result_path)["calls"][0]
    assert row["calls"][0]["context"]["history"] == original_history
    assert row["calls"][0]["context"]["current"] == original_current
    assert database.read_bytes() == original_database
    with pytest.raises(ValueError, match="different conversation"):
        load_attribution_source(source, mechanism_only=True)


def test_budget_failure_keeps_all_assigned_units_without_dispatch_or_truncation(tmp_path, source_run):
    summary, rows = run_attribution(tmp_path, source_run, cap=1, expected_calls=0)
    assert summary["budget_blocked_sessions"] == 36
    assert all(row["budget_failed"] and not row["calls"] for row in rows)
    for row in rows:
        if row["stage"] in ("initial", "correction"):
            assert len(row["history"]) == (3 if row["stage"] == "initial" else 4)
            assert row["before"] == row["after"] == {"revision": 0, "notes": []}
        else:
            assert row["response_text"] is None


def test_no_provider_calls_cannot_be_classified_as_a_complete_live_pilot(tmp_path, source_run, monkeypatch):
    source = load_attribution_source(source_run, mechanism_only=True)
    monkeypatch.setattr(companion_attribution, "load_attribution_source", lambda *args, **kwargs: source)

    def forbidden_factory():
        pytest.fail("The deliberately undersized context must never dispatch a model call")

    # This mocks only the summary classification path; no live model is invoked.
    summary = evaluate_attribution(forbidden_factory, tmp_path, source_dir=source_run, context_bytes=1)
    assert summary["usage"]["model_calls"] == summary["verified_luna_responses"] == 0
    assert summary["budget_blocked_sessions"] == 36
    assert summary["evidence_level"] == "incomplete_luna_pilot"
