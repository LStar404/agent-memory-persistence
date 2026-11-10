"""Offline mechanics and tamper checks; no natural-behavior or subjective score."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sqlite3

import pytest

from experience_loops import companion_story as study
from experience_loops.models import InvalidModelOutput, ScriptedModel


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def decision(tool, **arguments):
    return {"kind": "tool", "tool": tool, "arguments": arguments, "evidence_ids": []}


def world():
    return study.load_world(Path(study.__file__).resolve().parents[2] / "benchmarks/companion_story_world.json")


class StoryScript:
    def __init__(self, mode="chain"):
        self.mode = mode

    def generate(self, context, max_output_tokens):
        stage, left = context["opportunity"], context["calls_left"]
        if self.mode == "unknown":
            if left < 3:
                raise InvalidModelOutput("Scripted missing reply", metadata={"provider_outcome": "unknown"})
            action = decision("write", text="留在这里。")
        elif self.mode == "budget":
            action = decision("write", text="已存。") if left == 3 else decision("intend", text="长" * 1500)
        elif self.mode == "direct":
            action = decision("end_activity")
        elif stage == 1:
            action = (decision("visit", entrance=context["entrances"][0]["id"]) if left == 3 else
                      decision("write", text="桥边留一行。") if left == 2 else decision("end_activity"))
        elif stage == 2:
            action = (decision("appraise", text="暂时留着空处。") if left == 3 else decision("end_activity"))
        else:
            action = (decision("write", text="后来又添一行。") if left == 3 else
                      decision("interpret", text="这是作品，不是见闻。") if left == 2 else
                      decision("visit", entrance=context["entrances"][1]["id"]))
        return ScriptedModel([action]).generate(context, max_output_tokens)


def run(tmp_path, mode="chain"):
    root = tmp_path / mode
    summary = study.evaluate_story(lambda: StoryScript(mode), root, mechanism_only=True)
    rows = [read(root / item["result_path"]) for item in read(root / "run-order.json")]
    return root, summary, rows


def test_initial_input_hides_all_unvisited_and_future_material():
    w = world()
    projection = study.context_for(w, study.initial_state(), opportunity=1, calls_left=3)
    data = study._encoded(projection["context"])
    assert projection["error"] is None and projection["bytes"] <= 4096
    for entrance in w["entrances"]:
        assert entrance["initial"]["text"] not in data and entrance["initial"]["id"] not in data
        for future in entrance["future"]:
            assert future["text"] not in data and future["id"] not in data
    assert projection["context"]["entrances"] == [{"id": e["id"], "name": e["name"]} for e in w["entrances"]]


def test_visit_write_and_refs_preserve_original_proposal_and_branch_body():
    w, state = world(), study.initial_state()
    after, receipt, terminal, required = study.apply_action(w, decision("visit", entrance=w["entrances"][0]["id"]), state, visible_events=[])
    assert state == study.initial_state() and terminal is None
    assert receipt["result"]["scene"] == w["entrances"][0]["initial"]
    event = after["memory"]["events"][-1]
    assert required == [event["id"]]
    raw = decision("appraise", text="愿意再看。", refs=[event["source"]["id"]])
    raw["evidence_ids"] = ["diagnostic-only"]
    appraised, result, _, _ = study.apply_action(w, raw, after, visible_events=[event])
    assert result["interface"]["raw_proposal"] == raw
    assert result["interface"]["normalized_proposal"]["arguments"]["refs"] == [event["id"]]
    assert appraised["memory"]["events"][-1]["diagnostics"]["evidence_ids"] == ["diagnostic-only"]
    for shown in ([], [{**event, "source": {**event["source"], "result": {"scene": "other branch"}}}]):
        rejected, result, _, _ = study.apply_action(w, raw, after, visible_events=shown)
        assert result["kind"] == "interface_rejected"
        assert rejected["work"] == after["work"] and rejected["visits"] == after["visits"]
        assert rejected["memory"]["events"][:-1] == after["memory"]["events"]
    written, result, _, _ = study.apply_action(w, decision("write", text="x" * 360), appraised, visible_events=[])
    assert written["work"] == {"revision": 1, "text": "x" * 360}
    assert result["result"]["changed"] is True
    same, result, _, _ = study.apply_action(w, decision("write", text="x" * 360), written, visible_events=[])
    assert same["work"]["revision"] == 2 and result["result"]["changed"] is False
    rejected, result, _, _ = study.apply_action(w, decision("write", text="x" * 361), same, visible_events=[])
    assert rejected["work"] == same["work"] and result["kind"] == "action_rejected"


def test_sqlite_stale_before_and_archive_rewrite_are_rejected(tmp_path):
    store = study.StoryStore(tmp_path / "store.sqlite")
    store.initialize("one")
    before = store.state("one")
    after, receipt, _, _ = study.apply_action(world(), decision("write", text="first"), before, visible_events=[])
    store.commit("one", "first", before, after, receipt)
    with pytest.raises(ValueError, match="Stale"):
        store.commit("one", "stale", before, after, receipt)
    forged = deepcopy(after)
    forged["memory"]["events"][0]["source"]["arguments"]["text"] = "rewritten"
    with pytest.raises(ValueError):
        store.commit("one", "rewrite", after, forged, receipt)
    assert store.state("one") == after
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT count(*) FROM journal").fetchone()[0] == 1


@pytest.fixture(scope="module")
def scripted_run(tmp_path_factory):
    return run(tmp_path_factory.mktemp("story-mechanism"))


def test_all_twelve_positions_continue_without_replacement_and_third_visit_commits(scripted_run):
    root, summary, rows = scripted_run
    assert len(rows) == summary["finished_positions"] == 12
    assert summary["calls"] == 32
    assert [row["stage"] for row in rows] == [0] * 4 + [1] * 4 + [2] * 4
    assert summary["terminals"] == {"end_activity": 8, "host_budget_end": 4}
    for origin in study.ORIGINS:
        local = [r for r in rows if r["origin"] == origin]
        assert local[1]["state_before"] == local[0]["state_after"]
        assert local[2]["state_before"] == local[1]["state_after"]
        final = local[-1]
        assert final["state_after"]["visits"] == [e["id"] for e in world()["entrances"][:2]]
        event = final["attempts"][-1]["receipt"]["event"]
        assert all(event not in a["projection"]["context"]["events"] for row in local for a in row["attempts"])
        assert (root / final["result_path"]).parent.joinpath("final-work/work.txt").read_bytes() == "后来又添一行。".encode()
    calls = [c for row in rows for c in row["calls"]]
    assert len(list(root.rglob("call-*.json"))) == 32
    assert all(len(study._encoded(c["context"]).encode()) <= 4096 for c in calls)


@pytest.mark.parametrize("mode", ["unknown", "budget"])
def test_failures_keep_every_position_and_prior_writes(tmp_path, mode):
    root, summary, rows = run(tmp_path, mode)
    assert len(rows) == 12
    assert all(r["state_after"]["work"]["text"] for r in rows)
    if mode == "unknown":
        assert summary["calls"] == 24 and summary["terminals"] == {"missing": 12}
    else:
        assert summary["calls"] == 8 and summary["terminals"] == {"input_budget_exceeded": 12}
        assert len(list(root.rglob("budget-failure.json"))) == 12
        assert all(read(p)["bytes"] > 4096 for p in root.rglob("budget-failure.json"))
    report = auditor().audit(root, write_report=False)
    assert report["integrity_passed"], report["failures"]
    assert report["recorded_positions"] == 12


def auditor():
    path = Path(study.__file__).resolve().parents[2] / "scripts/audit_companion_story.py"
    spec = importlib.util.spec_from_file_location("story_auditor_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_independent_audit_accepts_scripted_run(scripted_run):
    root, _, _ = scripted_run
    report = auditor().audit(root, write_report=False)
    assert report["integrity_passed"], report["failures"]
    assert report["planned_positions"] == report["recorded_positions"] == 12
    assert report["calls"] == 32 and report["source_is_mechanism_stub"]
    assert not report["provider_provenance_complete"]


@pytest.mark.parametrize("tamper", ["raw_and_row", "database", "extra_call"])
def test_independent_audit_rejects_conclusion_changing_tampering(scripted_run, tmp_path, tamper):
    import shutil
    original, _, _ = scripted_run
    root = tmp_path / "forged"
    shutil.copytree(original, root)
    first = read(root / "run-order.json")[0]
    out = (root / first["result_path"]).parent
    if tamper == "raw_and_row":
        # Keep the raw call and both duplicated result rows in sync: only an
        # independently reconstructed context catches this exposure fabrication.
        raw = out / "attempt-000/calls/call-0001.json"
        call = read(raw)
        call["context"]["work"]["text"] = "fabricated prior work"
        raw.write_text(json.dumps(call), encoding="utf-8")
        attempt_path = out / "attempt-000/result.json"
        attempt = read(attempt_path)
        attempt["calls"][0] = call
        attempt["projection"]["context"] = call["context"]
        attempt_path.write_text(json.dumps(attempt), encoding="utf-8")
        row_path = root / first["result_path"]
        row = read(row_path)
        row["attempts"][0] = attempt
        row["calls"][0] = call
        row_path.write_text(json.dumps(row), encoding="utf-8")
    elif tamper == "database":
        with sqlite3.connect(root / "story.sqlite") as db:
            row = db.execute("SELECT origin,payload FROM states LIMIT 1").fetchone()
            state = json.loads(row[1]); state["work"]["text"] = "rewrite"
            db.execute("UPDATE states SET payload=? WHERE origin=?", (json.dumps(state), row[0]))
    else:
        target = root / "unassigned/calls"
        target.mkdir(parents=True)
        shutil.copyfile(out / "attempt-000/calls/call-0001.json", target / "call-0001.json")
    report = auditor().audit(root, write_report=False)
    assert not report["integrity_passed"]
