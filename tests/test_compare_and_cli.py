import json
from pathlib import Path

import pytest

from agent_frameworks import __main__ as cli
from agent_frameworks import compare
from agent_frameworks.llm import LLM
from agent_frameworks.trace import AgentResult, Trace

from .conftest import FakeToolkit, ScriptedClient, text_response


class DummyAgent:
    """Draws a real map with one LLM call, so compare has something to chart."""

    framework = "Dummy"

    def __init__(self, llm, toolkit, log_dir, echo):
        self.llm, self.toolkit = llm, toolkit
        self.trace = Trace("dummy", log_dir, echo)

    def run(self):
        self.llm.ask("You are a dummy", "go")
        gdf = self.toolkit.compute_density(
            self.toolkit.fetch_population(), self.toolkit.fetch_boundaries()
        )
        path = self.toolkit.plot(gdf, "dummy.png")
        self.trace.add("done", "made a map")
        return AgentResult("Dummy", True, path, ["one"], "ok", self.trace)


class BrokenAgent(DummyAgent):
    framework = "Broken"

    def run(self):
        raise RuntimeError("kaboom")


@pytest.fixture
def frameworks(monkeypatch):
    monkeypatch.setattr(compare, "FRAMEWORKS", {"dummy": DummyAgent, "broken": BrokenAgent})


def test_every_framework_is_registered_with_the_cli():
    parser = cli.build_parser()
    for key in compare.FRAMEWORKS:
        assert parser.parse_args([key]).command == key
    assert set(cli.DESCRIPTIONS) == set(compare.FRAMEWORKS)


def test_run_framework_records_metrics(frameworks, toolkit, tmp_path):
    client = ScriptedClient({"": [text_response("hi")]})
    record = compare.run_framework(
        "dummy", client=client, toolkit=toolkit, log_dir=None, echo=False
    )
    assert record["success"] is True
    assert record["llm_calls"] == 1 and record["output_tokens"] == 20
    assert record["model"] == "claude-opus-5-5"


def test_run_framework_never_raises(frameworks, toolkit):
    record = compare.run_framework(
        "broken", client=ScriptedClient({}), toolkit=toolkit, log_dir=None, echo=False
    )
    assert record["success"] is False
    assert "RuntimeError: kaboom" in record["summary"]


def test_run_comparison_writes_results_and_charts(frameworks, toolkit, tmp_path):
    client = ScriptedClient({"": [text_response("hi")]})
    folder = compare.run_comparison(
        ["dummy", "broken"],
        results_dir=tmp_path / "results",
        client=client,
        toolkit=toolkit,
        log_dir=None,
        echo=False,
    )
    assert (folder / "metrics.json").exists()
    assert (folder / "metrics.png").exists()
    assert (folder / "maps.png").exists()
    latest, records = compare.load_latest(tmp_path / "results")
    assert latest == folder
    assert [r["framework"] for r in records] == ["Dummy", "Broken"]
    table = compare.report(records)
    assert "Dummy" in table and "ReAct team (LangGraph)" in table
    assert "Failures:\n- Broken: RuntimeError: kaboom" in table


def test_load_latest_without_results(tmp_path):
    with pytest.raises(FileNotFoundError):
        compare.load_latest(tmp_path / "nothing")


# ------------------------------------------------------------------ CLI


@pytest.fixture
def offline_cli(monkeypatch, tmp_path):
    """Point the CLI at the fake toolkit and a scripted client; keep .env out of it."""
    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(cli, "CensusToolkit", lambda output_dir: FakeToolkit(tmp_path / "out"))
    monkeypatch.chdir(tmp_path)

    def use_script(routes):
        client = ScriptedClient(routes)
        monkeypatch.setattr(cli, "LLM", lambda model=None: LLM(client=client, model=model))
        return client

    return use_script


def test_cli_runs_a_framework(offline_cli, capsys):
    offline_cli(
        {
            "router": [text_response("data_acquisition\ndata_processing\nvisualization")],
            "cartography": [
                text_response("colormap: Reds\nscheme: quantiles\nclasses: 5\nlog_scale: no")
            ],
        }
    )
    code = cli.main(["mrkl", "--quiet", "--log-dir", "traces"])
    out = capsys.readouterr().out
    assert code == 0
    assert "MRKL: success" in out
    assert "us_population_density_mrkl.png" in out
    assert list(Path("traces").glob("mrkl_*.json"))


def test_cli_returns_nonzero_when_no_map(offline_cli, capsys):
    offline_cli({"ReAct": [text_response("Thought: hmm\nAction: nothing")] * 10})  # max_steps
    assert cli.main(["react", "--quiet"]) == 1
    assert "FAILED" in capsys.readouterr().out


def test_cli_explains_missing_credentials(offline_cli, monkeypatch, capsys):
    class AuthError(Exception):
        pass

    AuthError.__module__ = "anthropic"

    def no_credentials(model=None):
        raise AuthError("Could not resolve authentication method")

    monkeypatch.setattr(cli, "LLM", no_credentials)
    assert cli.main(["cot"]) == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_cli_analysis_only_without_results(offline_cli, capsys):
    assert cli.main(["compare", "--analysis-only"]) == 2
    assert "Run a comparison first" in capsys.readouterr().err


def test_cli_analysis_only_prints_saved_results(offline_cli, tmp_path, capsys):
    folder = tmp_path / "agent_results" / "20260101_000000"
    folder.mkdir(parents=True)
    record = {"framework": "ReAct", "success": True, "seconds": 3.0, "llm_calls": 5}
    (folder / "metrics.json").write_text(json.dumps([record]))
    assert cli.main(["compare", "--analysis-only"]) == 0
    assert "ReAct" in capsys.readouterr().out
