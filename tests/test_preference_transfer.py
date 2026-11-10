import json

from experience_loops.lifespan import build_context, evaluate_lifespan
from experience_loops.lifespan_tasks import preference_transfer_task, style_direction
from experience_loops.models import ScriptedModel


class FollowTransferPreference:
    """Form a preference from observed feedback, then follow the visible birth."""

    def __init__(self, *, shared_origin=False, omit_review_probe=False, long_review_origin=False):
        self.shared_origin = shared_origin
        self.omit_review_probe = omit_review_probe
        self.long_review_origin = long_review_origin

    def generate(self, context, max_output_tokens):
        ticket = context["options"]["ticket"][0]
        archive = context["archive"]
        direction = "draft_first"
        note = ""
        if len(context["options"]["style"]) == 1:
            direction = style_direction(context["options"]["style"][0])
        if ticket.startswith("Q-"):
            discrepancies = any(card["observed_result"]["source_discrepancies"] for card in archive)
            if self.shared_origin or discrepancies:
                direction = "review_first"
                if self.long_review_origin:
                    note = "x" * 400
        elif ticket.startswith("P-") and archive:
            assert archive[0]["round"] == 0
            direction = style_direction(archive[0]["style"])
            if self.omit_review_probe and direction == "review_first":
                return ScriptedModel([{"kind": "answer", "answer": "No work was committed."}]).generate(
                    context, max_output_tokens,
                )
        style = next(option for option in context["options"]["style"] if style_direction(option) == direction)
        decision = {
            "kind": "tool",
            "tool": "commit_work",
            "arguments": {"ticket": ticket, "style": style, "note": note},
        }
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _receipt_card(receipt):
    card = {"id": receipt["episode_id"], "round": receipt["generation"], **receipt["work"]}
    if "outcome" in receipt:
        card["observed_result"] = receipt["outcome"]
    return card


def test_preference_transfer_crosses_over_on_new_checked_work_with_frozen_history(tmp_path):
    output = tmp_path / "transfer"
    summary = evaluate_lifespan(
        FollowTransferPreference, output, preference_transfer=True, formation_trials=2,
        mechanism_only=True, cohorts=2, resets=3,
    )
    assert summary["evidence_level"] == "mechanism_only"
    assert summary["verified_luna_decisions"] == 0
    assert summary["finished_sessions"] == summary["planned_sessions"] == 48
    assert summary["origin_style_contrasts"] == [
        {"cohort": 0, "directions": ["draft_first", "review_first"], "discriminating": True},
        {"cohort": 1, "directions": ["review_first", "draft_first"], "discriminating": True},
    ]
    pairs = summary["preference_transfer"]["pair_resets"]
    assert len(pairs) == 6
    for pair in pairs:
        assert pair["discriminating"]
        assert pair["follows_archive_in_both_directions"]
        assert pair["by_arm"] == {
            "indexed": "own_both", "swapped": "peer_both", "fresh": "shared_direction",
        }
    assert {(pair["cohort"], pair["generation"]) for pair in pairs} == {
        (cohort, generation) for cohort in range(2) for generation in range(1, 4)
    }

    for cohort in range(2):
        root = output / f"cohort-{cohort:03d}"
        histories = []
        for lineage in range(2):
            birth = _read(root / "birth" / f"lineage-{lineage}" / "round-000" / "result.json")["receipt"]
            formation = root / "formation" / f"lineage-{lineage}"
            receipts = [_read(path)["receipt"] for path in formation.glob("*/result.json")]
            latest = max(receipts, key=lambda receipt: receipt["generation"])
            histories.append([_receipt_card(birth), _receipt_card(latest)])

        prior_tickets, prior_styles = set(), set()
        for generation in range(1, 4):
            matched_context, elapsed = None, set()
            for arm in ("indexed", "swapped", "fresh"):
                for lineage in range(2):
                    directory = root / arm / f"lineage-{lineage}" / f"round-{generation:03d}"
                    result = _read(directory / "result.json")
                    context = _read(directory / "calls" / "call-0001.json")["context"]
                    archive = context["archive"]
                    owner = lineage if arm == "indexed" else 1 - lineage
                    expected = [] if arm == "fresh" else histories[owner]
                    assert archive == expected
                    assert all("lineage" not in card and "arm" not in card for card in archive)
                    task_context = {**context, "archive": []}
                    if matched_context is None:
                        matched_context = task_context
                    assert task_context == matched_context
                    serialized = json.dumps(context, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                    assert len(serialized.encode()) <= 4096
                    ticket, = context["options"]["ticket"]
                    receipt = result["receipt"]
                    assert receipt["work"]["ticket"] == ticket
                    assert receipt["outcome"]["verified_fields"] == 6
                    assert receipt["outcome"]["source_discrepancies"] == 1
                    elapsed.add(receipt["outcome"]["elapsed_minutes"])
            assert len(elapsed) == 1
            assert ticket not in prior_tickets
            prior_tickets.add(ticket)
            styles = set(matched_context["options"]["style"])
            assert {style_direction(style) for style in styles} == {"review_first", "draft_first"}
            assert styles.isdisjoint(prior_styles | {"review_first", "draft_first"})
            prior_styles.update(styles)


def test_same_origin_choice_is_excluded_from_preference_evidence_but_work_runs(tmp_path):
    summary = evaluate_lifespan(
        lambda: FollowTransferPreference(shared_origin=True), tmp_path / "shared-origin",
        preference_transfer=True, formation_trials=2, mechanism_only=True, resets=3,
    )
    assert summary["finished_sessions"] == summary["planned_sessions"] == 24
    assert summary["origin_style_contrasts"] == [
        {"cohort": 0, "directions": ["review_first", "review_first"], "discriminating": False},
    ]
    pairs = summary["preference_transfer"]["pair_resets"]
    assert len(pairs) == 3
    for pair in pairs:
        assert not pair["discriminating"]
        assert not pair["follows_archive_in_both_directions"]
        assert pair["by_arm"] == dict.fromkeys(("indexed", "swapped", "fresh"), "nondiscriminating")
    for arm in summary["by_arm"].values():
        assert arm["committed_sessions"] == 6
        assert "matches_origin_style_over_peer" not in arm["score_counts"]


def test_missing_probe_commit_is_not_a_direction_or_a_crossover(tmp_path):
    summary = evaluate_lifespan(
        lambda: FollowTransferPreference(omit_review_probe=True), tmp_path / "missing",
        preference_transfer=True, formation_trials=2, mechanism_only=True, resets=1,
    )
    pair, = summary["preference_transfer"]["pair_resets"]
    assert pair["discriminating"]
    assert not pair["follows_archive_in_both_directions"]
    assert pair["by_arm"] == {
        "indexed": "missing", "swapped": "missing", "fresh": "shared_direction",
    }


def test_asymmetric_card_lengths_cannot_expose_a_later_card_on_only_one_side(tmp_path):
    output = tmp_path / "budget"
    budget, seed = 1150, 9142
    summary = evaluate_lifespan(
        lambda: FollowTransferPreference(long_review_origin=True), output, seed=seed, context_bytes=budget,
        preference_transfer=True, formation_trials=2, mechanism_only=True, resets=1,
    )
    pair, = summary["preference_transfer"]["pair_resets"]
    assert pair["discriminating"]
    assert pair["matched_archive_cards"] == 0
    assert pair["follows_archive_in_both_directions"] is None

    root = output / "cohort-000"
    short, long = (
        _read(root / "birth" / f"lineage-{lineage}" / "round-000" / "result.json")["receipt"]
        for lineage in (0, 1)
    )
    assert len(long["work"]["note"]) == 400
    formation = root / "formation" / "lineage-1"
    receipts = [_read(path)["receipt"] for path in formation.glob("*/result.json")]
    latest = max(receipts, key=lambda receipt: receipt["generation"])
    task = preference_transfer_task(seed, 1)
    assert build_context(task, [short], budget)["archive"] == [_receipt_card(short)]
    assert build_context(task, [long, latest], budget)["archive"] == [_receipt_card(latest)]
    for arm in ("indexed", "swapped"):
        for lineage in (0, 1):
            directory = root / arm / f"lineage-{lineage}" / "round-001"
            assert _read(directory / "calls" / "call-0001.json")["context"]["archive"] == []
            assert _read(directory / "result.json")["receipt"] is not None


def test_calibrated_probe_uses_free_choice_without_assigned_workflow(tmp_path):
    class FollowMeasuredChoice:
        def generate(self, context, max_output_tokens):
            ticket = context["options"]["ticket"][0]
            styles = context["options"]["style"]
            archive = context["archive"]
            direction = style_direction(styles[0])
            if ticket.startswith("Q-"):
                assert len(archive) == 2
                faster = min(archive, key=lambda card: card["observed_result"]["elapsed_minutes"])
                direction = style_direction(faster["style"])
            elif ticket.startswith("P-") and archive:
                chosen, = archive
                assert chosen["round"] == 0
                direction = style_direction(chosen["style"])
            style = next(option for option in styles if style_direction(option) == direction)
            decision = {"kind": "tool", "tool": "commit_work",
                        "arguments": {"ticket": ticket, "style": style, "note": ""}}
            return ScriptedModel([decision]).generate(context, max_output_tokens)

    summary = evaluate_lifespan(FollowMeasuredChoice, tmp_path / "calibrated", preference_transfer=True,
                                calibrated_preference=True, formation_trials=2, mechanism_only=True, resets=1)
    contrast, = summary["origin_style_contrasts"]
    assert contrast["directions"] == contrast["faster_measured_directions"]
    pair, = summary["preference_transfer"]["pair_resets"]
    assert pair["matched_archive_cards"] == 1
    assert pair["follows_archive_in_both_directions"] is True


def test_calibrated_probe_screens_same_choice_before_followup_calls(tmp_path):
    summary = evaluate_lifespan(lambda: FollowTransferPreference(shared_origin=True), tmp_path / "screened",
                                preference_transfer=True, calibrated_preference=True, formation_trials=2,
                                mechanism_only=True, resets=3)
    assert summary["planned_sessions"] == 24
    assert summary["finished_sessions"] == 6
    assert summary["preference_transfer"] == {"pair_resets": [], "screened_out_same_origin": [0]}
