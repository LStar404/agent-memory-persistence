"""The optional intention route retains the fixed budget and saved-plan guards."""

from pathlib import Path
import pytest
from experience_loops import cli


def test_saved_plan_route(monkeypatch, capsys):
    from experience_loops import companion_intention_activity as study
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
        assert output == Path("runs/intention-cli-never-created")
        assert kwargs == {"seed": 13843, "context_bytes": 4096}
        return {"mechanism_only": True}

    monkeypatch.setattr(cli, "_luna_factory", factory)
    monkeypatch.setattr(study, "evaluate_intention_activity", evaluate)
    cli.main(["companion", "--chatgpt-plan", "--intention-activity", "--seed", "13843",
              "--output", "runs/intention-cli-never-created"], saved_plan_only=True)
    assert contracts == ["final_decision_v1"]
    assert '"mechanism_only": true' in capsys.readouterr().out


@pytest.mark.parametrize("extra,saved,expected", [
    ([], False, "requires the ChatGPT plan transport"),
    (["--chatgpt-plan", "--typesetting"], False, "Choose one companion study"),
    (["--chatgpt-plan", "--revision-from", "runs/earlier"], False, "Choose one companion study"),
    (["--chatgpt-plan", "--context-bytes", "8192"], False, "fixed 4096-byte"),
    (["--chatgpt-plan", "--output", "../outside"], True, "inside the workspace runs directory"),
])
def test_invalid_routes_stop_before_auth(monkeypatch, capsys, extra, saved, expected):
    def forbidden(*args, **kwargs):
        raise AssertionError("No authentication is allowed")
    monkeypatch.setattr(cli, "_luna_factory", forbidden)
    with pytest.raises(SystemExit) as error:
        cli.main(["companion", "--output", "runs/intention-cli-never-created", "--intention-activity", *extra],
                 saved_plan_only=saved)
    assert error.value.code == 2
    assert expected in capsys.readouterr().err
