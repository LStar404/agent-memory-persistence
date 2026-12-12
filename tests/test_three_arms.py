"""Paired delivery tests with scripted decisions and on-disk memory."""

import json
from contextlib import closing

import pytest

from experience_loops.memory import MemoryStore
from scripts import run_three_arms as arms


def rows(out):
    return [json.loads(line) for line in
            (out / "transcript.jsonl").read_text(encoding="utf-8").splitlines()]


def test_delivery_conditions_share_seeds_and_score_the_actual_plan(tmp_path):
    class Probe(arms.Fake):
        def generate(self, context, tokens):
            if context["current"].startswith("这里"):
                return super().generate(context, tokens)
            if "memory" in context:
                seen = context["memory"]
            elif context["history"]:
                seen = json.loads(context["history"][-1]["text"])["result"]
            else:
                return {"decision": {"kind": "tool", "tool": "recall_recent"}}
            return {"decision": {"kind": "final",
                                 "answer": " ".join(r["text"] for r in seen) or "无记录"}}

    custom = "封面破了。"
    summary = arms.run(tmp_path, Probe(), "probe", 1, noise=1, with_index=True,
                       seed_mode="corr_custom", corr_text=custom)
    assert len(summary) == 12
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["corrections"] == [custom]
    assert manifest["incomplete_cells"] == []
    stores = []
    for row in rows(tmp_path):
        assert row["plan"] == arms.BOOK_PLAN
        assert row["clause_hit"] == (row["condition"] == "own")
        assert (custom in row["answer2"]) == (row["condition"] == "own")
        assert max(row["input_bytes"]) <= 4096
        if row["condition"] == "own":
            with closing(MemoryStore(tmp_path / f"0-{row['arm']}-own.sqlite")) as store:
                stores.append(store.records())
    assert len(stores) == 4 and all(store == stores[0] for store in stores)
    for arm in ("auto", "indexed"):
        cell = summary[arm + "/own"]
        assert cell["target_shown_and_clause"] == cell["called_and_clause"] == 1


def test_same_counts_do_not_imply_target_present(tmp_path):
    class NoiseOnly(arms.Fake):
        def generate(self, context, tokens):
            if context["current"].startswith("这里") or "memory" in context:
                return super().generate(context, tokens)
            if context["history"]:
                return {"decision": {"kind": "final", "answer": arms.BOOK_PLAN}}
            return {"decision": {"kind": "tool", "tool": "recall",
                                 "arguments": {"query": "那天天气"}}}

    summary = arms.run(tmp_path, NoiseOnly(), "noise", 1, noise=5, with_index=True,
                       seed_mode="orig2")
    for arm in ("auto", "indexed"):
        cell = summary[arm + "/own"]
        assert cell["recall_called"] == cell["recall_hit"] == cell["called_and_clause"] == 1
        assert cell["target_shown"] == cell["target_shown_and_clause"] == 0
    indexed = next(r for r in rows(tmp_path) if r["arm"] == "indexed" and r["condition"] == "own")
    assert indexed["target_id"] in indexed["index_ids"]
    assert indexed["target_id"] not in indexed["reads"][0]["shown_ids"]


def test_followup_uses_open_store_and_actual_cycle_prompt(tmp_path):
    class Followup(arms.Fake):
        def generate(self, context, tokens):
            if context["current"] != arms.NUDGE:
                return super().generate(context, tokens)
            history = context["history"]
            if history[-1]["role"] != "tool":
                return {"decision": {"kind": "tool", "tool": "recall_recent"}}
            return {"decision": {"kind": "final", "answer": history[0]["text"]}}

    arms.run(tmp_path, Followup(), "followup", 2, cycle="revoke", nudge=True)
    for row in rows(tmp_path):
        assert row["nudge_status"] == "answered"
        assert row["nudge_answer"] == row["current"] == arms.CYCLES["revoke"][row["episode"]]
        assert bool(row["nudge_reads"][0]["shown_ids"]) == (row["condition"] != "empty")


def test_no_s2_answers_preserves_evidence_without_publishing_success(tmp_path):
    class FailedProvider(arms.Fake):
        def generate(self, context, tokens):
            if context["current"].startswith("这里"):
                return super().generate(context, tokens)
            raise RuntimeError("private provider diagnostics")

    with pytest.raises(SystemExit, match="No S2 answers"):
        arms.run(tmp_path, FailedProvider(), "offline", 1, nudge=True)
    assert not (tmp_path / "summary.json").exists()
    assert len(rows(tmp_path)) == 9
    for row in rows(tmp_path):
        assert row["status"] == "error" and row["nudge_status"] is None
        assert "private provider" not in json.dumps(row)


def test_injection_over_budget_and_retry_are_visible(tmp_path):
    class Retry(arms.Fake):
        tried = False

        def generate(self, context, tokens):
            if not self.tried:
                self.tried = True
                raise RuntimeError("retry")
            return super().generate(context, tokens)

    summary = arms.run(tmp_path, Retry(), "retry", 1, seed_mode="corr_custom",
                       corr_text="纸" * 1500, with_index=True)
    assert (tmp_path / "s1-0-retry.sqlite").exists()
    assert summary["inject/own"]["budget_failed"] == 1
    assert summary["forced/own"]["budget_failed"] == 1
    assert summary["indexed/own"]["answered"] == 1
    assert all(max(row["input_bytes"], default=0) <= 4096 for row in rows(tmp_path))


def test_long_prefix_does_not_establish_full_target_exposure(tmp_path):
    class LongPlan(arms.Fake):
        def generate(self, context, tokens):
            if context["current"].startswith("这里"):
                return {"decision": {"kind": "final", "answer": "下次我想" + "纸鸟" * 115 + "停到窗沿。"}}
            return super().generate(context, tokens)

    summary = arms.run(tmp_path, LongPlan(), "long", 1, with_index=True)
    assert summary["auto/own"]["recall_hit"] == 1
    assert summary["auto/own"]["target_shown"] == 0
    assert summary["indexed/own"]["target_shown"] == 1
    row = next(r for r in rows(tmp_path) if r["arm"] == "auto" and r["condition"] == "own")
    assert row["target_id"] in row["reads"][0]["partial_ids"]


def test_every_cycle_prompt_sees_all_materials(tmp_path, monkeypatch):
    monkeypatch.setattr(arms, "CONDS", ("own",))
    monkeypatch.setattr(arms, "ARMS", ("auto",))
    prompts = arms.CYCLES["three"]
    arms.run(tmp_path, arms.Fake(), "fake", len(prompts) * len(arms.UNIQUE), cycle="three")
    for prompt in prompts:
        seen = [r["material"] for r in rows(tmp_path) if r["current"] == prompt]
        assert sorted(seen) == sorted(arms.UNIQUE)


def test_bridge_can_request_simulated_read_without_external_execution(monkeypatch):
    pytest.importorskip("yaml")
    httpx = pytest.importorskip("httpx")
    from scripts import opencode_bridge as bridge

    monkeypatch.setenv("EXPERIMENT_MODEL", "offline-probe")
    for key in ("EXPERIMENT_REASONING_EFFORT", "EXPERIMENT_MAX_TOKENS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(bridge, "api_key", lambda: "offline")
    request = {"context": {"tools": [{"name": "open_memory"}]}, "max_output_tokens": 300}

    def respond(payload, headers):
        assert payload["model"] == "offline-probe"
        assert "synthetic tools" in payload["messages"][0]["content"]
        assert "open_memory" in payload["messages"][1]["content"]
        decision = {"kind": "tool", "tool": "open_memory", "arguments": {"id": "m1"}}
        return httpx.Response(200, json={"id": "local-test",
                                         "choices": [{"message": {"content": json.dumps(decision)}}]})

    monkeypatch.setattr(bridge, "_post", respond)
    response = bridge.decide(request)
    assert response["decision"]["arguments"] == {"id": "m1"}
    assert response["decision"]["tool"] == "open_memory"
