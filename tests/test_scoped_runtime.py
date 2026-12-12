"""Scope, exposure and read progress across real LangGraph checkpoints."""

from contextlib import closing
from copy import deepcopy
import hashlib

import pytest

from experience_loops.evaluation import comparative_validity
from experience_loops.memory import MemoryStore, RevisionConflict
from experience_loops.runtime import ExperienceLoop, Limits, canonical


def final(*ids):
    return {"kind": "final", "answer": "done", "evidence_ids": list(ids)}


def read(**args):
    return {"kind": "tool", "tool": "recall", "arguments": args}


class Recorder:
    def __init__(self, *proposals):
        self.calls = []
        self.proposals = proposals or (final(),)

    def generate(self, context, max_output_tokens):
        proposal = self.proposals[min(len(self.calls), len(self.proposals) - 1)]
        self.calls.append({"context": deepcopy(context)})
        return {"decision": proposal() if callable(proposal) else proposal}


@pytest.fixture
def store(tmp_path):
    with closing(MemoryStore(tmp_path / "memory.sqlite")) as db:
        yield db


def run(tmp_path, store, key, *proposals, strategy="state", limits=None, **scope):
    model = Recorder(*proposals)
    with closing(ExperienceLoop(tmp_path / key, store, model, limits=limits)) as loop:
        result = loop.run(key, "选择下一步", strategy=strategy, **scope)
    return result, [call["context"] for call in model.calls]


def test_empty_first_decision_then_scoped_news_survives_other_decisions_and_restart(tmp_path, store):
    scope = {"subject": "mira", "dimension": "art"}
    run(tmp_path, store, "empty", **scope)
    store.put_evidence("mine", "old sketch", "mira", "art", "self")
    store.put_evidence("sibling", "a song", "mira", "music", "self")
    for i in range(8):
        store.put_evidence(str(i), "another person's private note", "bob", "art", "self")
    run(tmp_path, store, "other", subject="bob", dimension="art")
    run(tmp_path, store, "neighbor", subject="mira", dimension="music")
    run(tmp_path, store, "global")
    run(tmp_path, store, "nonstate", strategy="reread", **scope)
    assert store.read_cursor(**scope) == 0
    with closing(MemoryStore(tmp_path / "memory.sqlite")) as reopened:
        result, (context,) = run(tmp_path, reopened, "again", final("mine"), **scope)
        assert result["status"] == "completed"
        assert [r["id"] for r in context["since_last_decision"]] == ["mine"]
        assert context["new_records_omitted"] == 0
        assert reopened.read_cursor(**scope) == reopened.revision
        _, (later,) = run(tmp_path, reopened, "third", **scope)
        assert later["since_last_decision"] == []


def test_stale_completion_cannot_consume_a_newer_update(tmp_path, store, monkeypatch):
    run(tmp_path, store, "initial", subject="mira")
    original = store.write_cursor

    def race(revision, **scope):
        if not store.get("later"):
            store.put_evidence("later", "a change", "mira", "art", "self")
        original(revision, **scope)

    monkeypatch.setattr(store, "write_cursor", race)
    result, (before, after) = run(tmp_path, store, "racing", subject="mira")
    assert result["repairs"] == 1 and not before["since_last_decision"]
    assert after["since_last_decision"][0]["id"] == "later"
    assert store.read_cursor(subject="mira") == 1
    with pytest.raises(RevisionConflict):
        original(0, subject="mira", require_current=True)


def test_failed_proposal_and_reused_run_id_do_not_advance_other_views(tmp_path, store):
    scope = {"subject": "alice"}
    run(tmp_path, store, "first", **scope)
    store.put_evidence("one", "change", "alice", "story", "self")
    result, _ = run(tmp_path, store, "fail", final("not-real"), **scope)
    assert result["status"] == "verification_failed"
    assert store.read_cursor(**scope) == 0
    with pytest.raises(ValueError, match="different inputs"):
        run(tmp_path, store, "first", subject="bob")
    store.put_evidence("two", "other", "bob", "story", "self")
    _, (first_bob,) = run(tmp_path, store, "bob", subject="bob")
    assert first_bob["since_last_decision"] == []


def test_scoped_summary_does_not_expand_hidden_support_or_expose_partial_and(tmp_path, store):
    store.put_evidence("private", "another person's note", "bob", "art", "self")
    store.put_evidence("mine", "eligible", "alice", "art", "self")
    store.put_evidence("song", "music text", "alice", "music", "self")
    branches = [["mine", "private"], ["song"], ["mine"]]
    store.derive("opinion", "A conclusion", "alice", "art", branches)
    scope = {"subject": "alice", "dimension": "art"}
    _, (context,) = run(tmp_path, store, "preview", strategy="state_evidence", **scope)
    assert "private" not in canonical(context) and "song" not in canonical(context)
    assert context["memory"][0]["support_summary"] == ["mine: eligible"]
    assert context["memory"][0]["omitted_support_sets"] == 2
    result, _ = run(tmp_path, store, "derived", read(id="opinion"), final(),
                    strategy="dependency", **scope)
    assert result["observations"][0]["result"]["records"][0]["support_sets"] == [["mine"]]
    assert len(store.get("opinion")["support_sets"]) == 3


def test_indexed_only_displays_pointers_until_an_explicit_scoped_read(tmp_path, store, monkeypatch):
    for i in range(10):
        store.put_evidence(f"m{i}", f"story body {i}", "mira", "art", "self")
    store.put_evidence("secret", "visitor", "bob", "art", "self")
    store.put_evidence("draft", "a rough idea", "mira", "art", "self", accepted=False)
    store.derive("note", "an interpretation", "mira", "art", [["m9"]])
    monkeypatch.setattr(store, "snapshot", lambda: pytest.fail("full snapshot"))
    monkeypatch.setattr(store, "records", lambda: pytest.fail("full archive"))
    result, turns = run(tmp_path, store, "index", final("m9"), read(subject="bob"),
                        read(id="m0"), final("m0"), strategy="indexed", subject="mira")
    assert result["status"] == "completed" and result["repairs"] == 1
    first = turns[0]
    assert first["memory"] == [] and "story body" not in canonical(first)
    assert first["memory_index"] == [{"id": f"m{i}", "dimension": "art"} for i in range(9, 3, -1)]
    assert first["omitted_records"] == 4
    assert "secret" not in canonical(turns)
    assert result["observations"][0]["result"]["records"] == []
    assert turns[-1]["observations"][-1]["result"]["records"] == [store.get("m0")]
    assert comparative_validity([{"context": c} for c in turns], "indexed")["status"] == "valid"
    first["memory_index"][0]["text"] = "unexpected"
    assert comparative_validity([{"context": first}], "indexed")["status"] == "invalid"


def test_indexed_read_retains_whole_newest_records_and_audits_omissions(tmp_path, store):
    for i in range(12):
        store.put_evidence(str(i), "窗" * 220, "mira", "art", "self")
    model = Recorder(read(limit=8), final("11"))
    limits = Limits(max_context_chars=2300, max_observation_chars=1500)
    with closing(ExperienceLoop(tmp_path / "fit", store, model, limits=limits)) as loop:
        result = loop.run("limited", "read", strategy="indexed")
        receipt = loop.journal.get("limited/tool/1")
    assert result["status"] == "completed"
    context = model.calls[-1]["context"]
    obs = context["observations"][0]
    assert obs["truncated"] and 0 < len(obs["result_ids"]) < 8
    assert obs["result_ids"][-1] == "11"
    assert obs["result"]["omitted_records"] == 12 - len(obs["result_ids"])
    assert len(canonical(context)) <= limits.max_context_chars
    receipts = {receipt["action_id"]: receipt}
    assert comparative_validity(model.calls, "indexed", receipts)["status"] == "valid"
    obs["result"]["omitted_records"] = 0
    assert comparative_validity(model.calls, "indexed", receipts)["status"] == "unverified"


@pytest.mark.parametrize("strategy", ["indexed", "state"])
def test_an_omitted_body_in_a_receipt_cannot_authorize_a_citation(tmp_path, store, strategy):
    store.put_evidence("long", "大" * 4000, "mira", "art", "self")
    limits = Limits(max_context_chars=1800, max_observation_chars=6000, max_repairs=1)
    result, turns = run(tmp_path, store, "omit", read(id="long"), final("long"),
                        strategy=strategy, limits=limits)
    assert result["status"] == "verification_failed"
    assert result["observations"][0]["result_ids"] == ["long"]
    assert all(not o["result_ids"] for o in turns[1]["observations"])


def test_revision_discards_old_read_but_keeps_receipt(tmp_path, store):
    store.put_evidence("m0", "withdrawn text", "mira", "art", "self")

    def revise():
        store.correct_self("m0", "m1", "updated text")
        return final("m0")

    result, turns = run(tmp_path, store, "update", read(id="m0"), revise, read(id="m1"),
                        final("m1"), strategy="indexed")
    assert result["status"] == "completed" and result["repairs"] == 1
    assert "withdrawn text" in canonical(turns[1])
    assert "withdrawn text" not in canonical(turns[2:])
    assert "updated text" in canonical(turns[-1])
    assert result["observations"][0]["result_ids"] == ["m0"]


def test_indexed_read_receipt_cannot_replace_the_body(tmp_path, store):
    store.put_evidence("large", "字" * 5000, "mira", "art", "self")
    result, turns = run(tmp_path, store, "oversize", read(id="large"), final("oversize/tool/1"),
                        strategy="indexed", limits=Limits(max_observation_chars=600))
    assert result["status"] == "verification_failed"
    assert turns[1]["observations"][0]["result"]["records"] == []
    assert turns[1]["observations"][0]["result_ids"] == []


@pytest.mark.parametrize("fault", ["delta", "extra_id", "fragment"])
def test_indexed_audit_rejects_content_and_visibility_mismatches(tmp_path, store, fault):
    store.put_evidence("item", "draft", "mira", "art", "self")
    _, turns = run(tmp_path, store, "example", read(id="item"), final("item"), strategy="indexed")
    last = turns[-1]
    if fault == "delta":
        last["since_last_decision"] = [store.get("item")]
    elif fault == "extra_id":
        last["observations"][0]["result_ids"].append("invisible")
    else:
        last["observations"][0].update(result='{"records":', truncated=True)
    assert comparative_validity([{"context": last}], "indexed")["status"] == "invalid"


def test_custom_tool_records_do_not_follow_memory_trim_rules():
    item = {"tool": "list_files", "result": {"records": ["entry"], "omitted_records": None}}
    original, summary = ExperienceLoop._observation_variants(item)
    assert original == item and summary["truncated"]


def test_nested_scoped_support_must_have_a_complete_live_path(tmp_path, store):
    store.put_evidence("private", "other", "bob", "art", "self")
    store.put_evidence("mine", "visible", "alice", "art", "self")
    store.put_evidence("draft", "unaccepted", "alice", "art", "self", accepted=False)
    store.derive("masked", "hidden premise", "alice", "art", [["private"], ["draft"]])
    store.derive("combined", "requires both", "alice", "art", [["mine", "masked"]])
    store.derive("independent", "either", "alice", "art", [["combined"], ["mine"]])
    scope = dict(subject="alice", dimension="art")
    result, turns = run(tmp_path, store, "nested", final("combined"), final("independent"),
                        strategy="state_evidence", **scope)
    assert result["status"] == "completed" and result["repairs"] == 1
    claim, = turns[0]["memory"]
    assert claim["id"] == "independent" and claim["support_sets"] == [["mine"]]
    assert claim["support_summary"] == ["mine: visible"]
    assert "hidden premise" not in canonical(turns)
    assert not store.read_window(record_id="combined", **scope)["records"]
    assert store.read_window(record_id="independent", **scope)["records"][0]["support_sets"] == [["mine"]]
    assert store.get("combined")["status"] == "active"


def test_full_indexed_read_checks_text_digest_and_receipt(tmp_path, store):
    store.put_evidence("n", "original", "alice", "art", "self")
    with closing(ExperienceLoop(tmp_path / "audit", store, Recorder(read(id="n"), final("n")))) as loop:
        result = loop.run("audit", "read", strategy="indexed")
        receipt = loop.journal.get("audit/tool/1")
    calls = [{"context": result["context"]}]
    receipts = {receipt["action_id"]: receipt}
    assert comparative_validity(calls, "indexed", receipts)["status"] == "valid"
    assert comparative_validity(calls, "indexed", {})["status"] == "unverified"
    observation, = calls[0]["context"]["observations"]
    row, = observation["result"]["records"]
    row["text"] = "substituted"
    assert comparative_validity(calls, "indexed")["status"] == "unverified"
    observation["result_sha256"] = hashlib.sha256(canonical(observation["result"]).encode()).hexdigest()
    assert comparative_validity(calls, "indexed", receipts)["status"] == "unverified"
    del row["text"]
    assert comparative_validity(calls, "indexed", receipts)["status"] == "invalid"


def test_two_legacy_trims_keep_an_auditable_prefix(tmp_path, store):
    store.put_evidence("n", "字" * 5100, "alice", "art", "self")
    model = Recorder(read(id="n"), final())
    limits = Limits(max_context_chars=1800, max_observation_chars=4000)
    with closing(ExperienceLoop(tmp_path / "legacy", store, model, limits=limits)) as loop:
        result = loop.run("legacy", "read", strategy="state")
        receipt = loop.journal.get("legacy/tool/1")
    observation, = result["context"]["observations"]
    assert observation["result"] == canonical(receipt["result"])[:200]
    assert observation["result_ids"] == []
    receipts = {receipt["action_id"]: receipt}
    assert comparative_validity(model.calls, "state", receipts)["status"] == "valid"


def test_offline_revision_replay():
    from experiment.replay_memory_architecture import replay

    result = replay()
    assert result["mechanism_only"] and not result["delivery_performed"]
    assert result["evidence"] == "n2" and result["version"] == 2
    assert result["before"] == "送原稿" and result["after"] == "原稿留馆，送抄本"
    assert result["revision_input_bytes"] <= 4096 and result["stale_retry"] == "rejected"
