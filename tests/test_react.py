import pytest

from agent_frameworks.react import ReActAgent, parse_step

from .conftest import text_response

STYLE = "colormap: viridis\nscheme: natural_breaks\nclasses: 6\nlog_scale: yes"


def step(thought, action, extra=""):
    """
    Build a fake ReAct reply with a thought and an action.

    :param thought: Thought text
    :param action: Action name
    :param extra: Extra lines after the action, such as a map style
    :return: A fake text response
    """
    return text_response(f"Thought: {thought}\nAction: {action}\n{extra}")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Thought: get data\nAction: fetch_census_data", ("get data", "fetch_census_data")),
        ("**Thought:** plan\n**Action:** `create_map`", ("plan", "create_map")),
        ("Reasoning: older label\nAction: Finish", ("older label", "finish")),
        ("no structure", ("", "")),
    ],
)
def test_parse_step(text, expected):
    """
    Check that a reply is parsed into a thought and a lower-case action.

    :param text: Reply text from the model
    :param expected: Expected thought and action
    """
    assert parse_step(text) == expected


def test_happy_path_builds_map_and_feeds_observations_back(make_llm, toolkit, tmp_path):
    """
    Check that a full run draws the map and feeds each observation into the next prompt.

    :param make_llm: Factory for an LLM backed by a scripted client
    :param toolkit: Fake census toolkit
    :param tmp_path: Temporary directory from pytest
    """
    llm, client = make_llm(
        {
            "ReAct": [
                step("Need population first.", "fetch_census_data"),
                step("Need shapes.", "fetch_boundaries"),
                step("Join and divide.", "compute_density"),
                step("Skewed data, log scale.", "create_map", STYLE),
                step("Done.", "finish"),
            ]
        }
    )
    result = ReActAgent(llm=llm, toolkit=toolkit, log_dir=tmp_path / "logs", echo=False).run()

    assert result.success
    assert result.output_path.exists()
    assert result.steps == [
        "fetch_census_data",
        "fetch_boundaries",
        "compute_density",
        "create_map",
        "finish",
    ]
    # The fourth prompt must contain the observation produced by the third action.
    fourth_prompt = client.requests[3]["messages"][0]["content"]
    assert "Observation: Computed density" in fourth_prompt
    map_observation = [
        entry for entry in result.trace.entries if entry.get("action") == "create_map"
    ][0]
    assert "'colormap': 'viridis'" in map_observation["content"]
    assert result.trace.path.exists()
    assert llm.usage.calls == 5


def test_recovers_from_an_out_of_order_action(make_llm, toolkit, tmp_path):
    """
    Check that an out-of-order action returns an error observation and the run recovers.

    :param make_llm: Factory for an LLM backed by a scripted client
    :param toolkit: Fake census toolkit
    :param tmp_path: Temporary directory from pytest
    """
    llm, client = make_llm(
        {
            "ReAct": [
                step("Try density straight away.", "compute_density"),
                step("Data missing; fetch it.", "fetch_census_data"),
                step("Now shapes.", "fetch_boundaries"),
                step("Now density.", "compute_density"),
                step("Map it.", "create_map", STYLE),
                step("Done.", "finish"),
            ]
        }
    )
    result = ReActAgent(llm=llm, toolkit=toolkit, log_dir=None, echo=False).run()
    assert result.success
    second_prompt = client.requests[1]["messages"][0]["content"]
    assert "Error: cannot compute density yet; missing population, boundaries" in second_prompt


def test_unknown_action_and_early_finish_are_observations(make_llm, toolkit):
    """
    Check that an unknown action and an early finish are returned as observations.

    :param make_llm: Factory for an LLM backed by a scripted client
    :param toolkit: Fake census toolkit
    """
    llm, client = make_llm(
        {
            "ReAct": [
                step("Hmm.", "download_everything"),
                step("Done?", "finish"),
                step("Fine.", "finish"),
            ]
        }
    )
    result = ReActAgent(llm=llm, toolkit=toolkit, log_dir=None, echo=False, max_steps=3).run()
    assert not result.success
    assert "unknown action 'download_everything'" in client.requests[1]["messages"][0]["content"]
    assert "the map has not been created yet" in client.requests[2]["messages"][0]["content"]


def test_tool_exceptions_become_observations(make_llm, toolkit):
    """
    Check that a tool exception is returned to the agent as an observation.

    :param make_llm: Factory for an LLM backed by a scripted client
    :param toolkit: Fake census toolkit
    """

    def broken():
        """
        Fail as an unreachable census server would.

        :raises ConnectionError: always
        """
        raise ConnectionError("census.gov unreachable")

    toolkit.fetch_population = broken
    llm, client = make_llm({"ReAct": [step("Fetch.", "fetch_census_data"), step("Give up.", "x")]})
    result = ReActAgent(llm=llm, toolkit=toolkit, log_dir=None, echo=False, max_steps=2).run()
    assert not result.success
    assert "ConnectionError: census.gov unreachable" in client.requests[1]["messages"][0]["content"]


def test_stops_at_max_steps(make_llm, toolkit):
    """
    Check that the agent stops after the maximum number of steps.

    :param make_llm: Factory for an LLM backed by a scripted client
    :param toolkit: Fake census toolkit
    """
    llm, _ = make_llm({"ReAct": [step("Again.", "fetch_census_data")] * 3})
    result = ReActAgent(llm=llm, toolkit=toolkit, log_dir=None, echo=False, max_steps=3).run()
    assert not result.success
    assert len(result.steps) == 3
