"""Offline checks of the actual model inputs and persisted tool results."""

import json
from contextlib import closing
from copy import deepcopy

import pytest

from experience_loops.memory import MemoryStore
from scripts.tool_memory_loop import TRUNCATION_NOTICE, run_loop


@pytest.fixture
def store(tmp_path):
    with closing(MemoryStore(tmp_path / "memory.sqlite")) as memory:
        yield memory


def tool(name, **arguments):
    return {"kind": "tool", "tool": name, "arguments": arguments}


def run(store, *calls, indexed=True, cap=4096, finish=True, **options):
    decisions = list(calls)
    if finish:
        decisions.append({"kind": "final", "answer": "done"})
    inputs = []

    def model(context, tokens):
        inputs.append(deepcopy(context))
        return {"decision": decisions[len(inputs) - 1]}

    result = run_loop(model, store, "这个下午你想做点什么？", [], 64, len(decisions),
                      indexed=indexed, cap=cap, **options)
    assert "error" not in result, result.get("error")
    assert not result["budget_failed"]
    assert result["input_bytes"] == [
        len(json.dumps(c, ensure_ascii=False).encode("utf-8")) for c in inputs
    ]
    assert max(result["input_bytes"]) <= cap
    assert len(inputs) == len(decisions)
    if finish:
        assert result["answer"] == "done"
    return result, inputs


def payload(context, index=-1):
    return json.loads(context["history"][index]["text"])


def test_directory_only_on_first_call_and_exact_read_returns_full_body(store):
    text = "纸鸟" * 150 + "落在窗沿"
    store.put_evidence("draft", text, "writer", "story", "self")
    state, (start, end) = run(store, tool("open_memory", id="draft"))
    assert start["memory_index"] == [{"id": "draft", "dimension": "story"}]
    assert "纸鸟" not in str(start)
    assert "memory_index" not in end
    assert payload(end)["result"] == [{"id": "draft", "text": text, "provenance": "self"}]
    assert state["reads"][0]["shown_ids"] == ["draft"]
    assert state["recall_exact"]


def test_directory_keeps_newest_whole_entries_and_does_not_count_as_read(store):
    for i in range(8):
        store.put_evidence(str(i), "正文", "writer", "标签", "self")
    full, _ = run(store)
    assert full["index_ids"] == list("765432")
    state, (context,) = run(store, cap=full["input_bytes"][0] - 1)
    assert state["index_ids"] == list("76543")
    assert [item["id"] for item in context["memory_index"]] == state["index_ids"]
    assert state["reads"] == []
    assert not state["recall_hit"]


@pytest.mark.parametrize("hidden", ["guest", "withdrawn", "unaccepted", "derived", "missing"])
def test_all_indexed_tools_exclude_ineligible_records_before_ranking(store, hidden):
    store.put_evidence("withdrawn", "纸鸟旧稿", "writer", "story", "self")
    store.correct_self("withdrawn", "own", "纸鸟新稿")
    store.put_evidence("unaccepted", "纸鸟草案", "writer", "story", "self", accepted=False)
    store.derive("derived", "纸鸟推测", "writer", "story", [["own"]])
    for key in ["guest", "g2", "g3", "g4", "g5", "g6"]:
        store.put_evidence(key, "纸鸟来信", "writer", "story", "visitor")
    before = store.snapshot()
    state, inputs = run(store, tool("recall", query="纸鸟来信"), tool("recall_recent"),
                        tool("open_memory", id=hidden), tool("retract", id=hidden))
    assert state["index_ids"] == ["own"]
    assert [r["shown_ids"] for r in state["reads"]] == [["own"], ["own"], []]
    assert payload(inputs[3])["result"] == []
    assert not payload(inputs[4])["result"]["ok"]
    assert not state["retract_ok"]
    assert store.snapshot() == before


def test_no_match_abstains_only_in_indexed_mode(store):
    store.put_evidence("own", "纸鸟", "writer", "story", "self")
    lookup = tool("recall", query="茶杯")
    indexed, _ = run(store, lookup)
    control, (start, end) = run(store, lookup, indexed=False, state_mode="field")
    assert indexed["reads"][0]["shown_ids"] == []
    assert not indexed["recall_hit"]
    assert "memory_index" not in start
    assert "open_memory" not in {t["name"] for t in start["tools"]}
    assert control["reads"][0]["fallback"]
    assert not control["recall_exact"]
    assert payload(end)["result"]["records"][0]["id"] == "own"


def test_commit_ids_survive_repeated_sessions_and_only_replacement_is_readable(tmp_path):
    path = tmp_path / "sessions.sqlite"
    ids = []
    for text in ("续写旧稿", "独立笔记"):
        with closing(MemoryStore(path)) as store:
            _, (_, end) = run(store, tool("commit", text=text))
            ids.append(payload(end)["result"]["id"])
    assert ids[0] != ids[1]
    with closing(MemoryStore(path)) as store:
        state, (_, end) = run(store, tool("retract", id=ids[0], text="另开新稿"))
        assert state["retract_ok"]
        correction = payload(end)["result"]["correction"]
    with closing(MemoryStore(path)) as store:
        state, inputs = run(store, tool("open_memory", id=ids[0]), tool("recall_recent"))
        assert state["index_ids"] == [correction, ids[1]]
        assert state["reads"][0]["shown_ids"] == []
        assert [r["text"] for r in payload(inputs[-1])["result"]] == ["独立笔记", "另开新稿"]
        assert store.get(ids[0])["status"] == "retracted"


@pytest.mark.parametrize("indexed", [False, True])
def test_trim_nested_state_keeps_newest_recent_items_and_tracks_shown_ids(store, indexed):
    for key in "abc":
        store.put_evidence(key, "纸" * 180 + key, "writer", "story", "self")
    options = dict(indexed=indexed, budget_policy="trim_memory", state_mode="field",
                   truncation_notice=True)
    full, _ = run(store, tool("recall_recent"), **options)
    state, (_, end) = run(store, tool("recall_recent"), cap=full["final_bytes"] - 1, **options)
    assert state["reads"][0]["result_ids"] == list("abc")
    assert state["reads"][0]["shown_ids"] == list("bc")
    assert payload(end, 0)["truncated"]
    assert payload(end, 0)["result"]["state"] == "found"
    assert [r["id"] for r in payload(end, 0)["result"]["records"]] == list("bc")
    assert payload(end, 1)["notice"] == TRUNCATION_NOTICE


def test_oversized_singleton_is_omitted_in_full_and_never_counted_as_shown(store):
    store.put_evidence("draft", "纸鸟" * 1000, "writer", "story", "self")
    state, (_, end) = run(store, tool("open_memory", id="draft"), state_mode="field")
    assert state["reads"][0]["result_ids"] == ["draft"]
    assert state["reads"][0]["shown_ids"] == []
    assert payload(end)["result"] == {"state": "over_budget", "records": []}
    assert payload(end)["truncated"]


def test_last_step_read_has_no_subsequent_model_input(store):
    store.put_evidence("draft", "纸鸟", "writer", "story", "self")
    state, _ = run(store, tool("open_memory", id="draft"), finish=False)
    assert state["exhausted"]
    assert state["reads"][0]["result_ids"] == ["draft"]
    assert state["reads"][0]["shown_ids"] is None


def test_missed_query_can_recover_by_id_without_injecting_body(store):
    store.put_evidence("draft", "续写纸鸟的故事", "writer", "story", "self")
    state, (_, retry, end) = run(store, tool("recall", query="上次那件事"),
                                  tool("open_memory", id="draft"))
    assert "纸鸟" not in str(retry)
    assert retry["memory_index"][0]["id"] == "draft"
    assert state["reads"][0]["retry_index_ids"] == ["draft"]
    assert [r["shown_ids"] for r in state["reads"]] == [[], ["draft"]]
    assert payload(end)["result"][0]["text"] == "续写纸鸟的故事"


def test_scripted_probe_checks_submitted_inputs_without_a_live_model():
    from experiment.benchmark_memory_reads import scripted_reads

    results = scripted_reads()
    assert results["specific"]["indexed"]["shown"] == ["m1"]
    assert results["absent"]["indexed"]["shown"] == []
    assert results["revised"]["indexed"]["shown"] == ["m8"]
    assert "m1" not in results["revised"]["auto"]["shown"]
    assert results["crowded"]["auto"]["over_budget"]
    crowded = results["crowded"]["indexed"]
    assert not crowded["over_budget"] and crowded["shown"] == ["m13", "m12", "m11", "m10"]
    assert max(crowded["input_bytes"]) <= 4096
