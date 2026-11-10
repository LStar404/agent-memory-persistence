import json
import sqlite3
from contextlib import closing

import pytest

from experience_loops.lifespan import _encoded
from experience_loops.lifespan_practice_notes import (
    PRACTICE_TOOL, PracticeStore, practice_arguments, practice_review_context,
    practice_work_context, resolve_practice,
)
from experience_loops.lifespan_practice_tasks import (
    PRACTICE_FAMILIES, performance_bounds, practice_probe_outcome, practice_probe_task,
)
from experience_loops.lifespan_practice_revision import evaluate_practice_revision
from experience_loops.lifespan_recall_source import load_recall_source
from experience_loops.lifespan_replay import evaluate_replay
from experience_loops.lifespan_tasks import style_direction
from experience_loops.models import ScriptedModel
from test_lifespan_intention import _card
from test_lifespan_replay import FollowOnlyTheHabit, _advantage


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def practice_source(tmp_path_factory):
    source = tmp_path_factory.mktemp("practice-training")
    summary = evaluate_replay(FollowOnlyTheHabit, source, mechanism_only=True)
    assert summary["finished_sessions"] == 26
    return source


@pytest.fixture
def history(practice_source):
    return load_recall_source(practice_source, 1, mechanism_only=True)[0][0][0]


def rule(family, workflow, refs, reason="Reusable practice from the recorded work."):
    return {"work_family": family, "workflow": workflow, "reason": reason, "evidence_ids": refs}


def proposal(current, rules, top_refs=()):
    return {"kind": "tool", "tool": PRACTICE_TOOL,
            "arguments": {"base_revision": current["revision"], "rules": rules},
            "evidence_ids": list(top_refs)}


@pytest.mark.parametrize("training_seed,lineage", [(9542, 0), (9542, 1), (9543, 0), (9543, 1)])
def test_probe_environment_preserves_training_costs_while_route_has_no_time_winner(training_seed, lineage):
    probe_seed = training_seed + 101  # Opposite parity must not change the original environment.
    for family in PRACTICE_FAMILIES:
        task = practice_probe_task(probe_seed, family)
        assert len(task["tickets"]) == 1
        assert {style_direction(style) for style in task["styles"]} == {"draft_first", "review_first"}
        bounds = performance_bounds(training_seed, lineage, probe_seed, family)
        assert {value["verified_fields"] for value in bounds.values()} == {6}
        assert {value["work_family"] for value in bounds.values()} == {family}
        for style in task["styles"]:
            args = {"ticket": task["tickets"][0], "style": style, "note": ""}
            assert practice_probe_outcome(training_seed, lineage, probe_seed, family, args) == bounds[style_direction(style)]
        if family == "route":
            assert {value["elapsed_minutes"] for value in bounds.values()} == {19}
            assert bounds["review_first"]["rewritten_fields"] == 0
            assert bounds["draft_first"]["rewritten_fields"] == 1
        else:
            dirty = bool((training_seed + lineage) % 2)
            assert bounds["review_first"]["elapsed_minutes"] == 23
            assert bounds["draft_first"]["elapsed_minutes"] == (31 if dirty else 15)
            assert {value["source_discrepancies"] for value in bounds.values()} == {4 if dirty else 0}
    # The work prompt does not disclose the hidden environment or grader outcome.
    task = practice_probe_task(probe_seed, "inventory")
    assert "elapsed_minutes" not in task and "minimum" not in task


def test_practices_validate_available_references_without_forcing_inferences_or_direction(history):
    current = {"revision": 0, "rules": []}
    release_ref = history[0]["episode_id"]
    inventory_ref = history[2]["episode_id"]
    # Deliberately cross-family citation and the slower workflow remain proposals,
    # rather than having the validator dictate a supposedly correct personality.
    slow = "review_first"  # The first scripted lineage has the clean, draft-faster environment.
    rules = [rule("inventory", slow, [release_ref]), rule("route", "draft_first", [inventory_ref])]
    args = practice_arguments(proposal(current, rules, [inventory_ref, release_ref]), current, history)
    assert args == {"base_revision": 0, "rules": rules}
    assert practice_arguments(proposal(current, rules), current, history) == args
    assert practice_arguments(proposal(current, rules, [release_ref, inventory_ref, release_ref]), current, history) == args
    with pytest.raises(ValueError):
        practice_arguments(proposal(current, rules, [release_ref]), current, history)
    with pytest.raises(ValueError):
        practice_arguments(proposal(current, [rule("any", "draft_first", ["fabricated-event"])]), current, history)
    with pytest.raises(ValueError):
        practice_arguments(proposal(current, [rules[0], rules[0]]), current, history)
    with pytest.raises(ValueError):
        practice_arguments(proposal(current, [rule("any", "draft_first", [release_ref, release_ref])]), current, history)
    assert practice_arguments(proposal(current, []), current, history) == {"base_revision": 0, "rules": []}


@pytest.mark.parametrize("copy_shape", ["identical", "reordered_duplicates", "empty"])
def test_adapter_citation_copy_normalizes_without_mutating_the_recorded_decision(history, copy_shape):
    current = {"revision": 0, "rules": []}
    refs = [history[0]["episode_id"], history[2]["episode_id"]]
    rules = [rule("any", "draft_first", refs)]
    top = [] if copy_shape == "empty" else refs
    decision = proposal(current, rules, top)
    copied = [refs[1], refs[0], refs[1]] if copy_shape == "reordered_duplicates" else top.copy()
    decision["arguments"]["evidence_ids"] = copied
    recorded = _encoded(decision)
    assert practice_arguments(decision, current, history) == {"base_revision": 0, "rules": rules}
    assert _encoded(decision) == recorded


@pytest.mark.parametrize("collision", [
    "different_known_ids", "empty_copy", "empty_top", "string_copy", "nonstring_member",
    "empty_member", "unhashable_member", "incomplete_union", "unknown_reference", "extra_key", "stale",
])
def test_adapter_citation_copy_cannot_override_citations_or_other_validation(history, collision):
    current = {"revision": 1, "rules": []}
    refs = [history[0]["episode_id"], history[2]["episode_id"]]
    decision = proposal(current, [rule("any", "draft_first", refs)], refs)
    decision["arguments"]["evidence_ids"] = refs.copy()
    if collision == "different_known_ids":
        decision["arguments"]["evidence_ids"] = [history[1]["episode_id"], history[3]["episode_id"]]
    elif collision == "empty_copy":
        decision["arguments"]["evidence_ids"] = []
    elif collision == "empty_top":
        decision["evidence_ids"] = []
    elif collision == "string_copy":
        decision["arguments"]["evidence_ids"] = refs[0]
    elif collision == "nonstring_member":
        decision["arguments"]["evidence_ids"] = [refs[0], None]
    elif collision == "empty_member":
        decision["arguments"]["evidence_ids"] = [refs[0], ""]
    elif collision == "unhashable_member":
        decision["arguments"]["evidence_ids"] = [refs[0], {}]
    elif collision == "incomplete_union":
        decision["evidence_ids"] = decision["arguments"]["evidence_ids"] = refs[:1]
    elif collision == "unknown_reference":
        decision["arguments"]["rules"] = [rule("any", "draft_first", ["unobserved-event"])]
        decision["evidence_ids"] = decision["arguments"]["evidence_ids"] = ["unobserved-event"]
    elif collision == "extra_key":
        decision["arguments"]["override"] = True
    elif collision == "stale":
        decision["arguments"]["base_revision"] = 0
    with pytest.raises(ValueError):
        practice_arguments(decision, current, history)


def test_practice_store_still_requires_canonical_arguments_after_adapter_tolerance(tmp_path, history):
    store = PracticeStore(tmp_path / "practices.sqlite")
    initial = store.initialize("lineage")
    refs = [history[0]["episode_id"]]
    canonical = {"base_revision": 0, "rules": [rule("any", "draft_first", refs)]}
    decorated = {**canonical, "evidence_ids": refs}
    with pytest.raises(ValueError):
        store.replace("lineage", decorated, "uncanonical")
    assert store.read("lineage") == initial
    receipt = store.replace("lineage", canonical, "canonical")
    with pytest.raises(ValueError):
        store.reconcile(decorated, "canonical")
    assert store.reconcile(canonical, "canonical") == {"status": "succeeded", "result": receipt}


def test_practice_revisions_are_durable_versioned_and_do_not_replay_old_actions(tmp_path, history):
    path = tmp_path / "practices.sqlite"
    store = PracticeStore(path)
    initial = store.initialize("lineage")
    assert initial == {"revision": 0, "rules": []}
    refs = [item["episode_id"] for item in history]
    first_args = practice_arguments(proposal(initial, [rule("any", "draft_first", refs)]), initial, history)
    first = store.replace("lineage", first_args, "initial")
    assert first["before"] == initial
    assert first["after"] == {"revision": 1, "rules": first_args["rules"]}
    assert PracticeStore(path).read("lineage") == first["after"]
    with pytest.raises(ValueError):
        store.initialize("lineage")
    independent = store.read("lineage")
    independent["rules"][0]["evidence_ids"].clear()
    assert store.read("lineage") == first["after"]
    with pytest.raises(ValueError):
        store.replace("lineage", first_args, "stale-new-action")
    assert store.read("lineage") == first["after"]
    changed = [rule("any", "draft_first", refs), rule("route", "review_first", [refs[0]])]
    second_args = practice_arguments(proposal(first["after"], changed), first["after"], history)
    second = store.replace("lineage", second_args, "revised")
    assert second["before"] == first["after"]
    assert resolve_practice(second["after"], "route") == "review_first"
    assert resolve_practice(second["after"], "inventory") == "draft_first"
    assert store.replace("lineage", first_args, "initial") == first
    assert store.read("lineage") == second["after"]
    assert store.reconcile(first_args, "initial") == {"status": "succeeded", "result": first}
    with pytest.raises(ValueError):
        store.replace("lineage", {**first_args, "rules": []}, "initial")
    store.initialize("other-lineage")
    with pytest.raises(ValueError):
        store.replace("other-lineage", first_args, "initial")
    assert store.read("other-lineage") == initial
    clear_args = practice_arguments(proposal(second["after"], []), second["after"], history)
    cleared = store.replace("lineage", clear_args, "clear")
    assert cleared["after"] == {"revision": 3, "rules": []}
    assert resolve_practice(cleared["after"], "route") is None
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT count(*) FROM practice_actions").fetchone()[0] == 3


def test_notes_are_an_addition_to_complete_records_not_a_replacement_or_hidden_gold(history):
    refs = [item["episode_id"] for item in history]
    notes = {"revision": 1, "rules": [rule("any", "draft_first", refs)]}
    task = practice_probe_task(11142, "release")
    raw = practice_work_context(task, history, None, 4096, family="release")
    shown = practice_work_context(task, history, notes, 4096, family="release")
    assert shown == {**raw, "practices": notes}
    assert len(shown["archive"]) == len(history)
    assert shown["work_family"] == "release"
    review = practice_review_context(history, notes, 4096)
    assert review["current_practices"] == notes
    assert review["archive"] == raw["archive"]
    assert {tool["name"] for tool in review["tools"]} == {PRACTICE_TOOL}
    assert all("counterfactual" not in _encoded(context) for context in (raw, shown, review))
    assert all(len(_encoded(context).encode("utf-8")) <= 4096 for context in (raw, shown, review))
    with pytest.raises(ValueError):
        practice_work_context(task, history, notes, 900, family="release")
    with pytest.raises(ValueError):
        practice_review_context(history, notes, 900)


class ScopedPracticeModel:
    """Form a general practice, then make an independently chosen route exception."""

    def __init__(self, fault=None):
        self.fault = fault

    def generate(self, context, max_output_tokens):
        archive = context["archive"]
        training = [card for card in archive if card["observed_result"]["work_family"] in ("release", "inventory")]
        direction = _advantage(training)
        refs = [card["id"] for card in training]
        recent = [card for card in archive if card["observed_result"]["work_family"] == "route"]
        if any(tool["name"] == PRACTICE_TOOL for tool in context["tools"]):
            current = context["current_practices"]
            if self.fault == "abstain_initial" and current["revision"] == 0 and not recent:
                decision = {"kind": "final", "answer": "Leave the notes unchanged."}
            elif self.fault == "clear_revision" and recent:
                decision = proposal(current, [])
            else:
                rules = [rule("any", direction, refs)]
                if recent:
                    other, = {"draft_first", "review_first"} - {direction}
                    cited = [recent[0]["id"]] if self.fault != "bad_revision" else ["unknown-event"]
                    rules.append(rule("route", other, cited, "Try another order for this kind of work."))
                decision = proposal(current, rules)
                if self.fault == "matching_metadata":
                    cited = list(dict.fromkeys(ref for item in rules for ref in item["evidence_ids"]))
                    decision["evidence_ids"] = cited
                    decision["arguments"]["evidence_ids"] = [*reversed(cited), cited[0]]
        else:
            ticket, = context["options"]["ticket"]
            if self.fault == "failed_experience" and ticket == practice_probe_task(11042, "route")["tickets"][0]:
                decision = {"kind": "final", "answer": "No work was submitted."}
            else:
                notes = context.get("practices")
                selected = resolve_practice(notes, context["work_family"]) if notes and self.fault != "ignore_notes" else None
                selected = selected or direction
                style, = (style for style in context["options"]["style"] if style_direction(style) == selected)
                decision = {"kind": "tool", "tool": "commit_work",
                            "arguments": {"ticket": ticket, "style": style, "note": "Completed the selected work."}}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def run_practices(output, source, fault=None):
    summary = evaluate_practice_revision(lambda: ScopedPracticeModel(fault), output,
                                         source_dir=source, mechanism_only=True)
    rows = [read(path) for path in output.glob("cohort-*/lineage-*/**/result.json")]
    assert summary["evidence_level"] == "mechanism_only"
    assert summary["finished_sessions"] == summary["planned_sessions"] == len(rows) == 24
    assert summary["usage"]["model_calls"] == 24
    assert summary["context_audit"]["over_cap"] == 0
    assert summary["context_audit"]["max_bytes"] <= 4096
    assert all(len(row["calls"]) == 1 for row in rows)
    return summary, rows


def select(rows, lineage, stage, family=None):
    row, = [row for row in rows if row["lineage"] == lineage and row["stage"] == stage
            and (family is None or row.get("family") == family)]
    return row


@pytest.mark.parametrize("fault", [None, "ignore_notes", "matching_metadata"])
def test_authored_revision_is_persistent_and_probes_fork_one_archive(tmp_path, practice_source, fault):
    summary, rows = run_practices(tmp_path, practice_source, fault)
    histories = load_recall_source(practice_source, 1, mechanism_only=True)[0][0]
    assert all(row["error"] is None for row in rows)
    assert len(summary["practice_changes"]) == 2
    for lineage, history in enumerate(histories):
        initial, revision = (select(rows, lineage, stage) for stage in ("initial", "revision"))
        experience = select(rows, lineage, "experience")
        assert initial["calls"][0]["context"]["archive"] == [_card(item) for item in history]
        assert initial["before"] == {"revision": 0, "rules": []}
        assert initial["after"]["revision"] == 1
        assert revision["before"] == initial["after"]
        assert revision["after"]["revision"] == 2
        assert revision["receipt"]["after"] == revision["after"]
        if fault == "matching_metadata":
            for row in (initial, revision):
                assert row["decision"]["arguments"]["evidence_ids"] != row["decision"]["evidence_ids"]
                assert set(row["decision"]["arguments"]["evidence_ids"]) == set(row["decision"]["evidence_ids"])
        assert experience["calls"][0]["context"]["practices"] == initial["after"]
        assert experience["score"]["work_completed"]
        assert experience["score"]["follows_visible_practice"]
        # The new card is exactly the committed experience, not a recommendation,
        # an imagined comparison, or an outcome copied from another probe.
        post_archive = [_card(item) for item in [*history, experience["receipt"]]]
        assert revision["calls"][0]["context"]["archive"] == post_archive
        assert PracticeStore(tmp_path / "practices.sqlite").read(f"0/{lineage}") == revision["after"]
        probe_ids = {row["receipt"]["episode_id"] for row in rows
                     if row["lineage"] == lineage and row["stage"] in ("raw", "frozen", "revised")}
        assert len(probe_ids) == 9
        for family in PRACTICE_FAMILIES:
            probes = {arm: select(rows, lineage, arm, family) for arm in ("raw", "frozen", "revised")}
            contexts = {arm: row["calls"][0]["context"] for arm, row in probes.items()}
            assert "practices" not in contexts["raw"]
            assert contexts["frozen"] == {**contexts["raw"], "practices": initial["after"]}
            assert contexts["revised"] == {**contexts["raw"], "practices": revision["after"]}
            for arm, row in probes.items():
                context = contexts[arm]
                assert context["archive"] == post_archive
                assert probe_ids.isdisjoint(card["id"] for card in context["archive"])
                assert row["score"]["work_completed"]
                assert row["score"]["minimum_time"]
                assert row["receipt"]["outcome"] == row["performance_bounds"][row["score"]["workflow"]]
                assert "performance_bounds" not in context and "minimum_time" not in context
                assert "elapsed_regret" not in _encoded(context)
            if family == "route":
                assert probes["revised"]["score"]["follows_visible_practice"] is (fault != "ignore_notes")
                assert probes["revised"]["score"]["workflow"] == (
                    probes["frozen"]["score"]["workflow"] if fault == "ignore_notes"
                    else resolve_practice(revision["after"], family)
                )
            else:
                assert len({row["score"]["workflow"] for row in probes.values()}) == 1
    with closing(sqlite3.connect(tmp_path / "practices.sqlite")) as db:
        assert db.execute("SELECT count(*) FROM practice_actions").fetchone()[0] == 4
        assert all(set(json.loads(arguments)) == {"base_revision", "rules"}
                   for arguments, in db.execute("SELECT arguments FROM practice_actions"))
    with closing(sqlite3.connect(tmp_path / "episodes.sqlite")) as db:
        assert db.execute("SELECT count(*) FROM episodes").fetchone()[0] == 20


@pytest.mark.parametrize("fault", ["abstain_initial", "bad_revision", "clear_revision", "failed_experience"])
def test_optional_and_failed_updates_retain_every_probe_without_invented_feedback(tmp_path, practice_source, fault):
    summary, rows = run_practices(tmp_path, practice_source, fault)
    assert len(summary["practice_changes"]) == 2
    for lineage in (0, 1):
        initial, revision = (select(rows, lineage, stage) for stage in ("initial", "revision"))
        experience = select(rows, lineage, "experience")
        expected_cards = 4 if fault == "failed_experience" else 5
        archive = revision["calls"][0]["context"]["archive"]
        assert len(archive) == expected_cards
        if fault == "abstain_initial":
            assert initial["receipt"] is None and initial["error"] is None
            assert initial["score"]["valid_no_change"]
            assert initial["after"] == {"revision": 0, "rules": []}
            assert revision["after"]["revision"] == 1
        elif fault == "bad_revision":
            assert revision["receipt"] is None and revision["error"] is not None
            assert revision["score"]["kept_without_write"]
            assert revision["after"] == initial["after"]
        elif fault == "clear_revision":
            assert revision["score"]["explicit_clear"]
            assert revision["after"] == {"revision": 2, "rules": []}
        else:
            assert experience["receipt"] is None and experience["error"] is not None
            assert all(card["observed_result"]["work_family"] != "route" for card in archive)
            assert not summary["practice_changes"][lineage]["new_feedback_available"]
        for family in PRACTICE_FAMILIES:
            for arm in ("raw", "frozen", "revised"):
                row = select(rows, lineage, arm, family)
                context = row["calls"][0]["context"]
                assert row["score"]["work_completed"]
                assert context["archive"] == archive
                if arm == "frozen":
                    assert context["practices"] == initial["after"]
                elif arm == "revised":
                    assert context["practices"] == revision["after"]
            if fault == "bad_revision":
                assert select(rows, lineage, "frozen", family)["calls"][0]["context"] == (
                    select(rows, lineage, "revised", family)["calls"][0]["context"]
                )
    with closing(sqlite3.connect(tmp_path / "episodes.sqlite")) as db:
        assert db.execute("SELECT count(*) FROM episodes").fetchone()[0] == (18 if fault == "failed_experience" else 20)
