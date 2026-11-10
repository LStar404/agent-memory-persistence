"""The new experiment route retains saved-plan and submission boundaries."""

from pathlib import Path

import pytest

from experience_loops import cli, companion_reentry


def test_reentry_saved_plan_route_keeps_exact_contract_without_authentication(monkeypatch, capsys):
    calls = []

    class Model:
        def with_submission_contract(self, contract):
            calls.append(contract)
            return self

    def factory(args, parser, *, saved_plan_only):
        assert saved_plan_only and args.chatgpt_plan
        return Model

    def evaluate(provider, output, **kwargs):
        assert isinstance(provider(), Model)
        assert output == Path("runs/reentry-cli-never-created")
        assert kwargs == {"source_dir": Path("runs/companion-initiation-luna-v1"), "seed": 13342, "context_bytes": 4096}
        return {"mechanism_only": True}

    monkeypatch.setattr(cli, "_luna_factory", factory)
    monkeypatch.setattr(companion_reentry, "evaluate_reentry", evaluate)
    cli.main(["companion", "--chatgpt-plan", "--reentry-from", "runs/companion-initiation-luna-v1",
              "--output", "runs/reentry-cli-never-created", "--seed", "13342"], saved_plan_only=True)
    assert calls == ["final_decision_v1"]
    assert '"mechanism_only": true' in capsys.readouterr().out


@pytest.mark.parametrize("extra,saved,expected", [
    ([], False, "requires the ChatGPT plan transport"),
    (["--chatgpt-plan", "--initiation-from", "runs/source"], False, "Choose one companion study"),
    (["--chatgpt-plan", "--reentry-from", "../outside"], True, "inside the workspace runs directory"),
])
def test_reentry_invalid_routes_stop_before_any_authentication(monkeypatch, capsys, extra, saved, expected):
    def forbidden(*args, **kwargs):
        raise AssertionError("No authentication or provider creation is allowed")

    monkeypatch.setattr(cli, "_luna_factory", forbidden)
    with pytest.raises(SystemExit) as exc:
        cli.main(["companion", "--output", "runs/reentry-cli-never-created", "--reentry-from", "runs/source", *extra],
                 saved_plan_only=saved)
    assert exc.value.code == 2
    assert expected in capsys.readouterr().err
