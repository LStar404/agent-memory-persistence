"""Exercise source boundaries and the paired card replay without provider calls."""

from copy import deepcopy
import json

import pytest

from experience_loops import cli, companion_card_fields as study
from experience_loops.models import ScriptedModel


def event(event_id, assistant):
    return {"id": event_id, "day": 1, "user": "一起写小卡。", "assistant": assistant}


def read(path):
    return json.loads(path.read_bytes())


@pytest.fixture
def source(tmp_path, monkeypatch):
    cases = []
    for index in range(4):
        card = event(f"card-{index}", "我挑“门虚掩着”这个细节。小卡名叫《天亮》；上面写：等天亮再续。")
        followup = event(f"later-{index}", "《天亮》\n给明天留一个位置。" if index else None)
        cases.append({
            "case": f"case-{index}",
            "history": [card, event(f"closure-{index}", "下次见。"), followup],
            "common_card_event_id": card["id"], "prior_event_id": followup["id"],
            "state": {"revision": 0, "notes": []},
            "replay_message": {"day": 2, "text": "从原来的短句选个细节，再续一句。"},
        })
    folder = tmp_path / "source"
    folder.mkdir()

    def verified_fixture(*_, **__):
        return {"source_run": folder.name, "cases": deepcopy(cases), "source_files": {}}

    monkeypatch.setattr(study, "load_carry_source", verified_fixture)
    return folder, cases


def test_each_field_has_an_exact_source_and_wrong_title_is_unclassified():
    card = event("origin", "我挑“门虚掩着”这个细节。小卡名叫《天亮》；上面写：等天亮再续。")
    later = event("wrong-title", "《另一张》\r\n给明天留一个位置。")
    projected = study.card_fields(card, later)
    assert projected["original"]["selection_explanation"] == {
        "text": "我挑“门虚掩着”这个细节。", "event_id": "origin", "role": "assistant"
    }
    assert projected["original"]["original_short_line"]["text"] == "等天亮再续。"
    assert "subtitle" not in projected["later"]
    assert projected["later"]["unclassified_reply"]["text"] == later["assistant"]

    unsupported = event("another-origin", "给这段回忆留一点空间。")
    assert study.card_fields(unsupported, event("missing-reply", None)) == {
        "original": {"unclassified_reply": {
            "text": unsupported["assistant"], "event_id": unsupported["id"], "role": "assistant"
        }},
        "later": None,
    }


def test_cli_preview_skips_transport_and_keeps_one_source_pair_per_case(tmp_path, monkeypatch, source, capsys):
    source_dir, cases = source
    out = tmp_path / "preview"

    def no_transport(*args, **kwargs):
        pytest.fail("Preview must run before initializing the provider")

    monkeypatch.setattr(cli, "_luna_factory", no_transport)
    cli.main(["companion", "--card-fields-from", str(source_dir), "--card-fields-preview", "--output", str(out)])
    summary = json.loads(capsys.readouterr().out)
    assert summary["planned_positions"] == 8
    assert summary["model_calls"] == summary["recorded_positions"] == 0
    assert summary["classified_original_lines"] == 4
    assert summary["classified_subtitles"] == 3
    assert summary["missing_prior_replies"] == 1
    assert not list(out.rglob("call-*.json"))
    for pair, origin in zip(read(out / "paired-inputs.json"), cases, strict=True):
        whole = pair["inputs"]["whole_events"]["context"]
        fields = pair["inputs"]["card_fields"]["context"]
        assert {k: v for k, v in whole.items() if k != "card_memory"} == {
            k: v for k, v in fields.items() if k != "card_memory"
        }
        assert whole["card_memory"]["original"] == origin["history"][0]
        assert whole["card_memory"]["later"] == origin["history"][-1]
        memory = fields["card_memory"]
        if origin["history"][-1]["assistant"] is None:
            assert memory["later"] is None
        else:
            assert memory["later"]["subtitle"] == {
                "text": "给明天留一个位置。", "event_id": origin["prior_event_id"], "role": "assistant"
            }


def test_oversized_view_cannot_dispatch_or_drop_a_field(tmp_path, source):
    source_dir, cases = source
    cases[0]["history"][0]["user"] *= 1000  # The whole view must retain this original source text.
    original = deepcopy(cases)
    out = tmp_path / "comparison"
    seen = []

    def factory():
        seen.append(True)
        return ScriptedModel([{"kind": "final", "answer": "我想接着写天亮。"}])

    summary = study.evaluate_card_fields(factory, out, source_dir=source_dir, mechanism_only=True)
    assert len(seen) == summary["model_calls"] == 7
    assert summary["evidence_level"] == "mechanism_only"
    assert summary["recorded_positions"] == 8
    failure = read(out / "case-0/whole_events/result.json")
    assert failure["budget_failed"] and failure["input_bytes"] > 4096 and failure["calls"] == []
    success = read(out / "case-0/card_fields/result.json")
    assert success["response_text"] == "我想接着写天亮。"
    shown = success["calls"][0]["context"]["card_memory"]["original"]
    assert shown["original_short_line"]["text"] == "等天亮再续。"
    assert shown["selection_explanation"]["text"] == "我挑“门虚掩着”这个细节。"
    assert cases == original
