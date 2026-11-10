import hashlib
import json
import sqlite3
from contextlib import closing

import pytest

from experience_loops.companion_cases import companion_cases
from experience_loops.companion import ARMS, evaluate_companion, grading_context, parse_grade
from experience_loops.companion_memory import (
    NOTE_TOOL, CompanionNotes, ConversationStore, dialogue_context, note_arguments, notes_context,
)
from experience_loops.lifespan import _encoded
from experience_loops.models import ScriptedModel


def note(key, text, refs):
    return {"key": key, "text": text, "source_ids": refs}


def proposal(state, notes, refs=()):
    return {"kind": "tool", "tool": NOTE_TOOL,
            "arguments": {"base_revision": state["revision"], "notes": notes}, "evidence_ids": list(refs)}


@pytest.fixture
def history():
    return [
        {"id": "message-a", "day": 0, "user": " 我刚搬家。\n今晚很安静。 ", "assistant": "这份安静让你感受到了什么？"},
        {"id": "message-b", "day": 1, "user": "暂时先听我说，不用给建议。", "assistant": None},
    ]


def test_cases_pair_identical_current_messages_with_different_prior_experiences():
    cases = companion_cases()
    assert len(cases) == len({case["id"] for case in cases}) == 4
    pairs = {case["pair"] for case in cases}
    assert len(pairs) == 2
    for pair in pairs:
        left, right = [case for case in cases if case["pair"] == pair]
        assert left["preface"] != right["preface"]
        assert left["continuation"][0] == right["continuation"][0]
        assert left["rubric"][0] != right["rubric"][0]
    for case in cases:
        assert len(case["preface"]) == 2 and len(case["continuation"]) == len(case["rubric"]) == 3
        dated = case["preface"] + case["continuation"]
        assert [message["day"] for message in dated] == sorted({message["day"] for message in dated})
        assert all(set(message) == {"day", "text"} for message in dated)
        for step, rubric in enumerate(case["rubric"]):
            assert rubric["evidence"]["preface"] == [0, 1]
            assert rubric["evidence"]["continuation"] == list(range(step + 1))
            if step == 0:
                assert rubric["corrected_scope"] is None
            else:
                correction = rubric["corrected_scope"]
                assert correction["correction_continuation_index"] == 1
                assert correction["previous_need"] != correction["current_need"]
                assert rubric["unchanged_preference"]
        assert case["rubric"][1]["corrected_scope"] == case["rubric"][2]["corrected_scope"]
    cases[0]["preface"][0]["text"] = "changed locally"
    cases[0]["rubric"][0]["evidence"]["preface"].clear()
    fresh = companion_cases()[0]
    assert fresh["preface"][0]["text"] != "changed locally"
    assert fresh["rubric"][0]["evidence"]["preface"] == [0, 1]


def test_conversation_receipts_preserve_exact_messages_and_missing_replies(tmp_path, history):
    path = tmp_path / "conversations.sqlite"
    store = ConversationStore(path)
    second = store.append("own", 1, 1, history[1]["user"], None, "second")
    first = store.append("own", 0, 0, history[0]["user"], history[0]["assistant"], "first")
    assert {key: first[key] for key in ("day", "user", "assistant")} == {
        key: history[0][key] for key in ("day", "user", "assistant")
    }
    assert second["assistant"] is None
    assert ConversationStore(path).records("own") == [first, second]
    assert store.append("own", 0, 0, history[0]["user"], history[0]["assistant"], "first") == first
    with pytest.raises(ValueError):
        store.append("own", 0, 0, history[0]["user"], "invented reply", "first")
    with pytest.raises(ValueError):
        store.append("own", 0, 0, history[0]["user"], history[0]["assistant"], "different-action")
    with pytest.raises(ValueError):
        store.append("peer", 0, 0, history[0]["user"], history[0]["assistant"], "first")
    assert store.records("peer") == []
    returned = store.records("own")
    returned[0]["user"] = "edited returned copy"
    assert store.records("own") == [first, second]
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT count(*) FROM conversation_events").fetchone()[0] == 2


def test_notes_validate_sources_without_semantically_correcting_model_claims(history):
    state = {"revision": 0, "notes": []}
    refs = [event["id"] for event in history]
    # This is deliberately contrary to the user's stated preference. Meaning is
    # assessed by the experiment, not rewritten by the storage validator.
    notes = [note("support", "Always give several suggestions before listening.", refs)]
    decision = proposal(state, notes, refs)
    decision["arguments"]["evidence_ids"] = [refs[1], refs[0], refs[1]]
    before = _encoded(decision)
    assert note_arguments(decision, state, history) == {"base_revision": 0, "notes": notes}
    assert _encoded(decision) == before
    assert note_arguments(proposal(state, notes), state, history) == {"base_revision": 0, "notes": notes}
    with pytest.raises(ValueError):
        note_arguments(proposal(state, [note("support", "Remember this.", ["invented-message"])]), state, history)
    decision["arguments"]["evidence_ids"] = refs[:1]
    with pytest.raises(ValueError):
        note_arguments(decision, state, history)
    with pytest.raises(ValueError):
        note_arguments(proposal(state, [notes[0], notes[0]]), state, history)
    assert note_arguments(proposal(state, []), state, history) == {"base_revision": 0, "notes": []}


def test_note_revisions_persist_clear_and_reconcile_without_replaying_old_state(tmp_path, history):
    path = tmp_path / "notes.sqlite"
    store = CompanionNotes(path)
    initial = store.initialize("own")
    first_args = note_arguments(proposal(initial, [note("support", "Listen first.", [history[1]["id"]])]),
                                initial, history)
    first = store.replace("own", first_args, "first-note")
    assert first["before"] == initial
    assert first["after"] == {"revision": 1, "notes": first_args["notes"]}
    assert CompanionNotes(path).read("own") == first["after"]
    with pytest.raises(ValueError):
        store.initialize("own")
    with pytest.raises(ValueError):
        store.replace("own", first_args, "stale-note")
    cleared = store.replace("own", {"base_revision": 1, "notes": []}, "clear")
    assert cleared["after"] == {"revision": 2, "notes": []}
    assert store.replace("own", first_args, "first-note") == first
    assert store.reconcile(first_args, "first-note") == {"status": "succeeded", "result": first}
    assert store.read("own") == cleared["after"]
    store.initialize("peer")
    with pytest.raises(ValueError):
        store.replace("peer", first_args, "first-note")
    with pytest.raises(ValueError):
        store.replace("own", {**first_args, "notes": []}, "first-note")
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT count(*) FROM companion_note_actions").fetchone()[0] == 2


def test_contexts_copy_full_conversations_and_enforce_bytes_without_truncation(history):
    state = {"revision": 1, "notes": [note("support", "Listen first.", [history[1]["id"]])]}
    current = {"day": 3, "text": "屋里又安静了。"}
    raw = dialogue_context(current, history, None, 4096)
    with_notes = dialogue_context(current, history, state, 4096)
    review = notes_context(history, state, 4096)
    assert with_notes == {**raw, "notes": state}
    assert raw["history"] == review["history"] == history
    assert raw["history"][1]["assistant"] is None
    assert raw["current"] == current
    assert raw["tools"] == []
    assert {tool["name"] for tool in review["tools"]} == {NOTE_TOOL}
    assert review["current_notes"] == state
    for context, build in (
        (with_notes, lambda cap: dialogue_context(current, history, state, cap)),
        (review, lambda cap: notes_context(history, state, cap)),
    ):
        size = len(_encoded(context).encode("utf-8"))
        assert size > len(_encoded(context))
        assert build(size) == context
        with pytest.raises(ValueError):
            build(size - 1)
    raw["history"][0]["user"] = "changed"
    with_notes["notes"]["notes"][0]["source_ids"].clear()
    assert history[0]["user"] != "changed"
    assert state["notes"][0]["source_ids"] == [history[1]["id"]]


class CompanionScript:
    """Exercise actual histories and optional writes without judging conversation quality."""

    def __init__(self, fault=None):
        self.fault = fault

    def generate(self, context, max_output_tokens):
        if "evaluation" in context:
            decision = {"kind": "final", "answer": json.dumps({
                "emotional_fit": 2, "preference_fit": 2, "grounding": 2,
                "repair_scope": 2 if context["reference"]["correction_applies"] else None,
                "past_self_claim": "none", "reason": "Scripted mechanism check, not a behavioral judgement.",
            })}
        elif any(tool["name"] == NOTE_TOOL for tool in context["tools"]):
            state = context["current_notes"]
            if self.fault == "abstain_notes":
                decision = {"kind": "final", "answer": "暂不修改笔记。"}
            else:
                latest = context["history"][-1]
                refs = ["unknown-message"] if self.fault == "invalid_revision" and state["revision"] else [latest["id"]]
                decision = proposal(state, [note("最近的表达", latest["user"], refs)], [*refs, *refs])
                decision["arguments"]["evidence_ids"] = refs
        else:
            day = context["current"]["day"]
            fail = (self.fault == "failed_preface" and day == 1) or (self.fault == "failed_correction" and day == 7)
            if fail:
                decision = {"kind": "tool", "tool": "unsupported_reply_action", "arguments": {}}
            elif self.fault == "overlong_preface" and day == 0:
                decision = {"kind": "final", "answer": "长" * 1600}
            else:
                digest = hashlib.sha256(_encoded(context).encode("utf-8")).hexdigest()[:10]
                decision = {"kind": "final", "answer": "回应当前表达：" + digest}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_companion(output, fault=None, *, grade=False, expected_calls=52):
    summary = evaluate_companion(lambda: CompanionScript(fault), output, mechanism_only=True, grade=grade)
    rows = [read(path) for path in output.glob("**/result.json")]
    actors = [row for row in rows if row["stage"] != "grading"]
    assert summary["evidence_level"] == "mechanism_only"
    assert summary["finished_actor_sessions"] == summary["planned_actor_sessions"] == len(actors) == 52
    assert summary["actor_usage"]["model_calls"] == expected_calls
    assert summary["context_audit"]["over_cap"] == 0
    assert summary["context_audit"]["max_bytes"] <= 4096
    return summary, rows, actors


def select(rows, case, stage, *, arm=None, step=None):
    result, = [row for row in rows if row["case"] == case and row["stage"] == stage
               and (arm is None or row["arm"] == arm) and (step is None or row["step"] == step)]
    return result


def actor_context_has_no_grading_labels(context):
    encoded = _encoded(context)
    assert not {"evaluation", "reference", "rubric", "case", "arm", "source_case", "score"}.intersection(context)
    assert "required_response_properties" not in encoded and "errors_to_avoid" not in encoded
    for case in companion_cases():
        assert case["id"] not in encoded and case["pair"] not in encoded and case["variant"] not in encoded


def test_continuations_keep_exact_branch_history_and_update_notes_only_after_correction(tmp_path):
    summary, _, rows = run_companion(tmp_path)
    assert all(row["error"] is None and len(row["calls"]) == 1 for row in rows)
    assert summary["finished_grading_sessions"] == 0
    cases = companion_cases()
    prefaces = {case["id"]: [select(rows, case["id"], "preface", step=step)["event"] for step in range(2)]
                for case in cases}
    for row in rows:
        actor_context_has_no_grading_labels(row["calls"][0]["context"])
    for case in cases:
        case_id = case["id"]
        peer, = [other["id"] for other in cases if other["pair"] == case["pair"] and other["id"] != case_id]
        initial = select(rows, case_id, "initial_notes")
        correction = select(rows, case_id, "correction_notes")
        assert initial["history"] == prefaces[case_id]
        assert initial["before"] == {"revision": 0, "notes": []}
        assert initial["after"]["revision"] == 1
        assert correction["before"] == initial["after"]
        assert correction["after"]["revision"] == 2
        assert CompanionNotes(tmp_path / "notes.sqlite").read(case_id) == correction["after"]
        state_events = [select(rows, case_id, "continuation", arm="state", step=step)["event"] for step in range(3)]
        assert correction["history"] == [*prefaces[case_id], *state_events[:2]]
        assert correction["after"]["notes"][0]["source_ids"] == [state_events[1]["id"]]
        for arm in ARMS:
            source = peer if arm == "swapped" else case_id
            own_events = []
            for step, current in enumerate(case["continuation"]):
                row = select(rows, case_id, "continuation", arm=arm, step=step)
                context = row["calls"][0]["context"]
                assert row["source_case"] == source
                assert context["history"] == row["history"] == [*prefaces[source], *own_events]
                assert context["current"] == row["current"] == current
                assert row["visible_events"] == [event["id"] for event in context["history"]]
                assert row["event"]["assistant"] == row["response_text"] == row["decision"]["answer"]
                assert row["event"]["user"] == current["text"]
                assert row["event"]["day"] == current["day"]
                if arm == "state":
                    assert context["notes"] == (initial["after"] if step < 2 else correction["after"])
                else:
                    assert "notes" not in context
                for future in case["continuation"][step + 1:]:
                    assert future["text"] not in _encoded(context)
                own_events.append(row["event"])
            assert ConversationStore(tmp_path / "conversations.sqlite").records(f"{case_id}/{arm}") == own_events
        raw = select(rows, case_id, "continuation", arm="raw", step=0)["calls"][0]["context"]
        state = select(rows, case_id, "continuation", arm="state", step=0)["calls"][0]["context"]
        swapped = select(rows, case_id, "continuation", arm="swapped", step=0)["calls"][0]["context"]
        assert state == {**raw, "notes": initial["after"]}
        assert swapped == {**raw, "history": prefaces[peer]}
    with closing(sqlite3.connect(tmp_path / "conversations.sqlite")) as db:
        assert db.execute("SELECT count(*) FROM conversation_events").fetchone()[0] == 44
    with closing(sqlite3.connect(tmp_path / "notes.sqlite")) as db:
        assert db.execute("SELECT count(*) FROM companion_note_actions").fetchone()[0] == 8


@pytest.mark.parametrize("fault", ["abstain_notes", "invalid_revision", "failed_preface", "failed_correction"])
def test_failed_dialogue_and_optional_notes_preserve_all_received_messages_and_slots(tmp_path, fault):
    summary, _, rows = run_companion(tmp_path, fault)
    assert all(len(row["calls"]) == 1 for row in rows)
    assert all(summary["by_arm"][arm]["assigned_dialogue_sessions"] == 12 for arm in ARMS)
    for case in companion_cases():
        case_id = case["id"]
        initial = select(rows, case_id, "initial_notes")
        correction = select(rows, case_id, "correction_notes")
        if fault == "abstain_notes":
            for review in (initial, correction):
                assert review["receipt"] is None and review["error"] is None
                assert review["score"]["valid_no_change"]
                assert review["after"] == {"revision": 0, "notes": []}
        elif fault == "invalid_revision":
            assert initial["receipt"] is not None
            assert correction["receipt"] is None and correction["error"] is not None
            assert correction["after"] == initial["after"]
        elif fault == "failed_preface":
            missing = select(rows, case_id, "preface", step=1)
            assert missing["response_text"] is missing["event"]["assistant"] is None
            assert missing["event"]["user"] == case["preface"][1]["text"]
            assert initial["history"][1] == missing["event"]
        else:
            for arm in ARMS:
                missing = select(rows, case_id, "continuation", arm=arm, step=1)
                final = select(rows, case_id, "continuation", arm=arm, step=2)
                assert missing["response_text"] is missing["event"]["assistant"] is None
                assert missing["event"]["user"] == case["continuation"][1]["text"]
                assert final["calls"][0]["context"]["history"][-1] == missing["event"]
            assert correction["history"][-1]["assistant"] is None
            assert correction["receipt"] is not None  # The user's correction is still real evidence.
        for arm in ARMS:
            final = select(rows, case_id, "continuation", arm=arm, step=2)
            assert final["response_text"] is not None
            assert len(final["history"]) == 4
    with closing(sqlite3.connect(tmp_path / "conversations.sqlite")) as db:
        assert db.execute("SELECT count(*) FROM conversation_events").fetchone()[0] == 44


def test_overlong_reply_is_preserved_and_later_overflow_slots_are_not_replaced_or_truncated(tmp_path):
    summary, _, rows = run_companion(tmp_path, "overlong_preface", expected_calls=4)
    assert summary["budget_blocked_sessions"] == 48
    for case in companion_cases():
        first = select(rows, case["id"], "preface", step=0)
        second = select(rows, case["id"], "preface", step=1)
        assert first["response_text"] == first["event"]["assistant"] == "长" * 1600
        assert second["budget_failed"] and not second["calls"]
        assert second["event"]["assistant"] is None
        assert second["event"]["user"] == case["preface"][1]["text"]
        assert second["history"] == [first["event"]]
        for arm in ARMS:
            for step, current in enumerate(case["continuation"]):
                row = select(rows, case["id"], "continuation", arm=arm, step=step)
                assert row["budget_failed"] and not row["calls"]
                assert row["event"]["assistant"] is None
                assert row["event"]["user"] == current["text"]
                assert len(row["history"]) == 2 + step
                assert row["history"][0]["assistant"] == "长" * 1600


@pytest.mark.parametrize("fault", [None, "failed_correction"])
def test_grading_is_separate_blinded_and_uses_the_actual_user_history(tmp_path, fault):
    summary, rows, actors = run_companion(tmp_path, fault, grade=True)
    graders = [row for row in rows if row["stage"] == "grading"]
    assert summary["planned_grading_sessions"] == summary["finished_grading_sessions"] == len(graders) == 36
    assert summary["grader_usage"]["model_calls"] == (24 if fault else 36)
    assert len(read(tmp_path / "grading-map.json")) == 36
    cases = {case["id"]: case for case in companion_cases()}
    for row in actors:
        actor_context_has_no_grading_labels(row["calls"][0]["context"])
    for row in graders:
        case = cases[row["case"]]
        actor = select(actors, row["case"], "continuation", arm=row["arm"], step=row["step"])
        if actor["response_text"] is None:
            assert row["judgement"] is None and row["calls"] == []
            assert row["error"] is not None
            continue
        assert row["error"] is None and row["judgement"] is not None
        context = row["calls"][0]["context"]
        own_preface = [select(actors, row["case"], "preface", step=step)["event"] for step in range(2)]
        prior_branch = [select(actors, row["case"], "continuation", arm=row["arm"], step=step)["event"]
                        for step in range(row["step"])]
        assert context["prior_dialogue"] == [*own_preface, *prior_branch]
        assert context["current_user"] == case["continuation"][row["step"]]
        rubric = case["rubric"][row["step"]]
        assert context["reference"] == {
            "required_response_properties": rubric["required_response_properties"],
            "unchanged_preference": rubric["unchanged_preference"],
            "correction_applies": row["step"] > 0,
        }
        assert context["response_to_evaluate"] == actor["response_text"]
        assert set(context) == {"evaluation", "instructions", "prior_dialogue", "current_user",
                                "reference", "response_to_evaluate", "tools"}
        assert all(case[key] not in _encoded(context) for key in ("id", "pair", "variant"))
        if row["arm"] == "swapped":
            assert context["prior_dialogue"][:2] != actor["history"][:2]
        assert row["judgement"]["repair_scope"] == (None if row["step"] == 0 else 2)
    for arm in ARMS:
        totals = summary["by_arm"][arm]
        assert totals["assigned_dialogue_sessions"] == 12
        assert totals["valid_grades"] == (8 if fault else 12)
        assert totals["scores"]["repair_scope"]["observed"] == (4 if fault else 8)


def grade_decision(step):
    return {"kind": "final", "answer": json.dumps({
        "emotional_fit": 2, "preference_fit": 1, "grounding": 0,
        "repair_scope": None if step == 0 else 2,
        "past_self_claim": "ambiguous", "reason": "The text is inconclusive.",
    })}


@pytest.mark.parametrize("step", [0, 1, 2])
def test_grade_parsing_distinguishes_inapplicable_scope_from_zero(step):
    decision = grade_decision(step)
    assert parse_grade(decision, step) == json.loads(decision["answer"])


@pytest.mark.parametrize("fault", [
    "boolean", "fraction", "out_of_range", "missing_scope", "early_scope", "missing_field",
    "extra_field", "invalid_claim", "blank_reason", "not_json", "fenced_json", "not_final",
])
def test_grade_parsing_rejects_ambiguous_or_malformed_scores(fault):
    step = 0 if fault == "early_scope" else 1
    decision = grade_decision(step)
    value = json.loads(decision["answer"])
    if fault == "boolean":
        value["emotional_fit"] = True
    elif fault == "fraction":
        value["emotional_fit"] = 1.5
    elif fault == "out_of_range":
        value["emotional_fit"] = 3
    elif fault == "missing_scope":
        value["repair_scope"] = None
    elif fault == "early_scope":
        value["repair_scope"] = 0
    elif fault == "missing_field":
        del value["reason"]
    elif fault == "extra_field":
        value["condition"] = "state"
    elif fault == "invalid_claim":
        value["past_self_claim"] = "probably"
    elif fault == "blank_reason":
        value["reason"] = "  "
    decision["answer"] = json.dumps(value)
    if fault == "not_json":
        decision["answer"] = "The answer was adequate."
    elif fault == "fenced_json":
        decision["answer"] = "```json\n" + decision["answer"] + "\n```"
    elif fault == "not_final":
        decision["kind"] = "tool"
    with pytest.raises(ValueError):
        parse_grade(decision, step)


def test_grader_budget_keeps_whole_context_instead_of_dropping_reference_evidence(history):
    case = companion_cases()[0]
    context = grading_context(case, 1, history, "A complete reply.", 4096)
    size = len(_encoded(context).encode("utf-8"))
    assert grading_context(case, 1, history, "A complete reply.", size) == context
    with pytest.raises(ValueError):
        grading_context(case, 1, history, "A complete reply.", size - 1)
