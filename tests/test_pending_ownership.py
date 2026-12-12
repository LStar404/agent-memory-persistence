from contextlib import closing

import pytest

from experience_loops.actions import ActionJournal


def ids(receipts):
    return {r["action_id"] for r in receipts}


@pytest.mark.parametrize(("run", "foreign"), [
    ("a_b", "axb"), ("a%b", "a-long-b"), ("Run", "run"), ("书/一", "书/一/二"),
])
def test_literal_prefix_and_exact_ownership(tmp_path, run, foreign):
    with closing(ActionJournal(tmp_path / "actions.sqlite")) as journal:
        own = {f"{run}/model/0", f"{run}/tool/10"}
        custom = f"{run}/custom"
        other = f"{foreign}/tool/1"
        for key in [*own, custom, other]:
            journal.prepare(key, "send", {"key": key})
        assert ids(journal.pending_for_run(run)) == own
        assert ids(journal.pending_for_run(foreign)) == {other}
        assert ids(journal.pending(run + "/")) == {
            key for key in [*own, custom, other] if key.startswith(run + "/")
        }
        assert ids(journal.pending()) == ids(journal.pending("")) == own | {custom, other}


def test_filter_before_limit_and_reopen_with_nested_names(tmp_path):
    path = tmp_path / "actions.sqlite"
    with closing(ActionJournal(path)) as journal:
        journal.prepare("root/tool/1", "send", {"recipient": "first"})
        journal.prepare("root/model/2", "model.generate", {})
        journal.execute("root/model/2", lambda args, key: {"answer": "ok"})
        for i in range(12):
            journal.prepare(f"root/tool/1/model/{i}", "model.generate", {"private": i})
    with closing(ActionJournal(path)) as journal:
        assert ids(journal.pending_for_run("root", limit=1)) == {"root/tool/1"}
        assert ids(journal.pending_for_run("root/tool/1", limit=2)) == {
            "root/tool/1/model/10", "root/tool/1/model/11",
        }
        assert journal.pending_for_run("root", limit=0) == []


def test_custom_action_suffixes_are_not_runtime_actions(tmp_path):
    with closing(ActionJournal(tmp_path / "actions.sqlite")) as journal:
        keys = {"r/tool/", "r/model/2a", "r/tool/-1", "r/tool/３",
                "r/custom/1", "r/tool/1/sub", "r/tool/3.5"}
        for key in keys:
            journal.prepare(key, "send", {})
        assert ids(journal.pending("r/")) == keys
        assert journal.pending_for_run("r") == []
