"""Attention comparisons retain the saved exact-model plan route."""

from pathlib import Path
import pytest
from experience_loops import cli, companion_attention


def test_saved_plan_route(monkeypatch, capsys):
    contracts = []

    class Model:
        def with_submission_contract(self, contract):
            contracts.append(contract)
            return self

    def factory(args, parser, *, saved_plan_only):
        assert saved_plan_only and args.chatgpt_plan
        return Model

    def evaluate(provider, output, **kwargs):
        assert isinstance(provider(), Model)
        assert output == Path("runs/attention-cli-never-created")
        assert kwargs == {"source_dir": Path("runs/companion-space-luna-v1"), "seed": 13542, "context_bytes": 4096}
        return {"mechanism_only": True}

    monkeypatch.setattr(cli, "_luna_factory", factory)
    monkeypatch.setattr(companion_attention, "evaluate_attention", evaluate)
    cli.main(["companion", "--chatgpt-plan", "--attention-from", "runs/companion-space-luna-v1",
              "--output", "runs/attention-cli-never-created", "--seed", "13542"], saved_plan_only=True)
    assert contracts == ["final_decision_v1"]
    assert '"mechanism_only": true' in capsys.readouterr().out


@pytest.mark.parametrize("extra,saved,expected", [
    ([], False, "requires the ChatGPT plan transport"),
    (["--chatgpt-plan", "--space-from", "runs/source"], False, "Choose one companion study"),
    (["--chatgpt-plan", "--attention-from", "../outside"], True, "inside the workspace runs directory"),
])
def test_invalid_routes_stop_before_auth(monkeypatch, capsys, extra, saved, expected):
    def forbidden(*args, **kwargs):
        raise AssertionError("No authentication is allowed")

    monkeypatch.setattr(cli, "_luna_factory", forbidden)
    with pytest.raises(SystemExit) as error:
        cli.main(["companion", "--output", "runs/attention-cli-never-created", "--attention-from", "runs/source", *extra],
                 saved_plan_only=saved)
    assert error.value.code == 2
    assert expected in capsys.readouterr().err
