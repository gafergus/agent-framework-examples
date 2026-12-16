import pytest

from agent_frameworks.react_team_common import parse_reply, parse_verdict
from agent_frameworks.react_team_custom import ReActTeam
from agent_frameworks.react_team_langgraph import LangGraphReActTeam

from .conftest import text_response

TEAMS = [ReActTeam, LangGraphReActTeam]
SUPERVISOR = "You are the supervisor"


def worker(name):
    """
    Build the system prompt prefix for a worker.

    :param name: Name of the worker
    :return: The prompt prefix that routes requests to that worker
    """
    return f"You are the {name}"


def delegate(agent, instruction, thought="Next step."):
    """
    Build a supervisor reply that delegates to a worker.

    :param agent: Name of the worker
    :param instruction: Instruction for the worker
    :param thought: Thought text
    :return: A fake text response
    """
    return text_response(
        f"Thought: {thought}\nAction: delegate\nAgent: {agent}\nInstruction: {instruction}"
    )


def act(action, thought="Do it.", extra=""):
    """
    Build a worker reply that takes an action.

    :param action: Action name
    :param thought: Thought text
    :param extra: Extra lines after the action, such as a map style
    :return: A fake text response
    """
    return text_response(f"Thought: {thought}\nAction: {action}\n{extra}")


def finish(answer, thought="Done."):
    """
    Build a reply that finishes with an answer.

    :param answer: Final answer text
    :param thought: Thought text
    :return: A fake text response
    """
    return text_response(f"Thought: {thought}\nAction: finish\nAnswer: {answer}")


def full_script():
    """
    Build the scripted replies for a full run with one review revision.

    :return: Map of system prompt substring to queued responses
    """
    return {
        SUPERVISOR: [
            delegate("data_engineer", "Load population and boundaries."),
            delegate("gis_analyst", "Compute density for the contiguous states and summarise it."),
            delegate("cartographer", "Render the map; densities span three orders of magnitude."),
            delegate("reviewer", "Check the map."),
            delegate("cartographer", "Reviewer says: use quantiles with a log scale. Re-render."),
            delegate("reviewer", "Check the revised map."),
            finish("Map approved. Density is highest in the northeast."),
        ],
        worker("data_engineer"): [
            act("fetch_census_data"),
            act("fetch_boundaries"),
            finish("Loaded 'population' and 'boundaries'."),
        ],
        worker("gis_analyst"): [
            act("compute_density"),
            act("summarize_density"),
            finish("Stored 'density'; max/min ratio is large."),
        ],
        worker("cartographer"): [
            act(
                "create_map",
                extra="colormap: Blues\nscheme: equal_interval\nclasses: 5\nlog_scale: no",
            ),
            finish("Rendered with equal intervals."),
            act(
                "create_map",
                extra="colormap: YlOrRd\nscheme: quantiles\nclasses: 6\nlog_scale: yes",
            ),
            finish("Re-rendered with quantiles on a log scale."),
        ],
        worker("reviewer"): [
            act("inspect_map"),
            finish(
                "Equal intervals hide the skew.\nVERDICT: REVISE: use quantiles with a log scale"
            ),
            act("inspect_map"),
            finish("Quantiles on log scale show the spread.\nVERDICT: APPROVE"),
        ],
    }


@pytest.mark.parametrize("team_class", TEAMS)
def test_full_team_with_review_revision(team_class, make_llm, toolkit, tmp_path):
    """
    Check that a full team run revises after review and draws the approved map.

    :param team_class: ReAct team implementation under test
    :param make_llm: Factory for an LLM backed by a scripted client
    :param toolkit: Fake census toolkit
    :param tmp_path: Temporary directory from pytest
    """
    llm, client = make_llm(full_script())
    team = team_class(llm=llm, toolkit=toolkit, log_dir=tmp_path, echo=False)
    result = team.run()

    assert result.success, result.summary
    assert result.output_path.exists()
    assert result.steps == [
        "data_engineer",
        "gis_analyst",
        "cartographer",
        "reviewer",
        "cartographer",
        "reviewer",
    ]
    assert result.extra["reviewer_verdict"] == "approve"
    assert "northeast" in result.summary
    assert client.remaining() == {}
    assert team.tools.artifacts["map_style"].scheme == "quantiles"

    # The supervisor sees the reviewer's report as an Observation.
    supervisor_prompts = [
        request["messages"][0]["content"]
        for request in client.requests
        if SUPERVISOR in request["system"]
    ]
    assert "Observation: Equal intervals hide the skew." in supervisor_prompts[4]

    # Each delegation starts fresh: no earlier run or other worker's transcript.
    cartographer_prompts = [
        request["messages"][0]["content"]
        for request in client.requests
        if worker("cartographer") in request["system"]
    ]
    assert "Reviewer says: use quantiles" in cartographer_prompts[2]
    assert "Rendered with equal intervals" not in cartographer_prompts[2]
    assert "fetch_census_data" not in cartographer_prompts[2]


def test_custom_and_langgraph_send_identical_requests(make_llm, tmp_path):
    """
    Check that the custom and LangGraph teams send the model the same requests.
    Both share prompts, workers and tools, so LangGraph changes only the orchestration.

    :param make_llm: Factory for an LLM backed by a scripted client
    :param tmp_path: Temporary directory from pytest
    """
    from .conftest import FakeToolkit

    def requests_for(team_class, folder):
        """
        Run a team on the full script and collect what it sent the model.

        :param team_class: ReAct team implementation to run
        :param folder: Output folder for the fake toolkit
        :return: List of system prompt and first message pairs
        """
        llm, client = make_llm(full_script())
        team_class(llm=llm, toolkit=FakeToolkit(folder), log_dir=None, echo=False).run()
        return [
            (request["system"], request["messages"][0]["content"]) for request in client.requests
        ]

    custom = requests_for(ReActTeam, tmp_path)
    langgraph = requests_for(LangGraphReActTeam, tmp_path)
    # Map file names differ by design (one PNG per framework); compare everything else.

    def normalise(requests):
        """
        Remove the framework suffix from map file names.

        :param requests: List of system prompt and first message pairs
        :return: The pairs with the suffix removed
        """
        return [(system, content.replace("_langgraph", "")) for system, content in requests]

    assert len(custom) == len(langgraph) == 21  # 7 supervisor + 14 worker turns
    assert normalise(custom) == normalise(langgraph)


@pytest.mark.parametrize("team_class", TEAMS)
def test_bad_supervisor_action_is_reported_back(team_class, make_llm, toolkit):
    """
    Check that a delegation to an unknown worker is reported back to the supervisor.

    :param team_class: ReAct team implementation under test
    :param make_llm: Factory for an LLM backed by a scripted client
    :param toolkit: Fake census toolkit
    """
    llm, client = make_llm(
        {
            SUPERVISOR: [
                text_response("Thought: hmm\nAction: delegate\nAgent: intern\nInstruction: x"),
                finish("Giving up."),
            ]
        }
    )
    result = team_class(llm=llm, toolkit=toolkit, log_dir=None, echo=False).run()
    assert not result.success
    assert "Error: use 'Action: delegate'" in client.requests[1]["messages"][0]["content"]


@pytest.mark.parametrize("team_class", TEAMS)
def test_worker_cannot_use_another_workers_action(team_class, make_llm, toolkit):
    """
    Check that a worker cannot use an action that belongs to another worker.

    :param team_class: ReAct team implementation under test
    :param make_llm: Factory for an LLM backed by a scripted client
    :param toolkit: Fake census toolkit
    """
    llm, client = make_llm(
        {
            SUPERVISOR: [delegate("data_engineer", "Load data."), finish("Stop.")],
            worker("data_engineer"): [act("compute_density"), finish("Could not do that.")],
        }
    )
    team_class(llm=llm, toolkit=toolkit, log_dir=None, echo=False).run()
    second = [
        request for request in client.requests if worker("data_engineer") in request["system"]
    ][1]
    assert "'compute_density' is not one of your actions" in second["messages"][0]["content"]


@pytest.mark.parametrize("team_class", TEAMS)
def test_missing_artifact_points_to_the_right_teammate(team_class, make_llm, toolkit):
    """
    Check that a missing artifact error names the teammate who produces it.

    :param team_class: ReAct team implementation under test
    :param make_llm: Factory for an LLM backed by a scripted client
    :param toolkit: Fake census toolkit
    """
    llm, client = make_llm(
        {
            SUPERVISOR: [delegate("gis_analyst", "Compute density."), finish("Stop.")],
            worker("gis_analyst"): [act("compute_density"), finish("Need data first.")],
        }
    )
    team_class(llm=llm, toolkit=toolkit, log_dir=None, echo=False).run()
    second = [request for request in client.requests if worker("gis_analyst") in request["system"]][
        1
    ]
    assert (
        "'population' is not in the workspace yet; the data_engineer"
        in second["messages"][0]["content"]
    )


@pytest.mark.parametrize("team_class", TEAMS)
def test_worker_step_limit(team_class, make_llm, toolkit):
    """
    Check that a worker stops after its step limit.

    :param team_class: ReAct team implementation under test
    :param make_llm: Factory for an LLM backed by a scripted client
    :param toolkit: Fake census toolkit
    """
    llm, client = make_llm(
        {
            SUPERVISOR: [delegate("data_engineer", "Load data."), finish("Stop.")],
            worker("data_engineer"): [act("fetch_census_data")] * 2,
        }
    )
    team_class(llm=llm, toolkit=toolkit, log_dir=None, echo=False, worker_steps=2).run()
    assert "data_engineer stopped after 2 steps" in client.requests[-1]["messages"][0]["content"]


@pytest.mark.parametrize("team_class", TEAMS)
def test_delegation_budget(team_class, make_llm, toolkit):
    """
    Check that delegations past the budget are refused.

    :param team_class: ReAct team implementation under test
    :param make_llm: Factory for an LLM backed by a scripted client
    :param toolkit: Fake census toolkit
    """
    llm, client = make_llm(
        {
            SUPERVISOR: [
                delegate("data_engineer", "Load."),
                delegate("data_engineer", "Again."),
                finish("Out of budget."),
            ],
            worker("data_engineer"): [finish("Nothing to do.")],
        }
    )
    result = team_class(llm=llm, toolkit=toolkit, log_dir=None, echo=False, max_delegations=1).run()
    assert result.steps == ["data_engineer"]
    assert "delegation budget used up" in client.requests[-1]["messages"][0]["content"]


@pytest.mark.parametrize("team_class", TEAMS)
def test_supervisor_that_never_finishes_is_stopped(team_class, make_llm, toolkit):
    """
    Check that a supervisor that never finishes is stopped.

    :param team_class: ReAct team implementation under test
    :param make_llm: Factory for an LLM backed by a scripted client
    :param toolkit: Fake census toolkit
    """
    llm, _ = make_llm({SUPERVISOR: [text_response("Thought: thinking forever")] * 4})
    result = team_class(llm=llm, toolkit=toolkit, log_dir=None, echo=False, max_delegations=2).run()
    assert not result.success
    assert "stopped without finishing" in result.summary


def test_parse_reply_fields():
    """
    Check that reply fields are parsed and a multi-line answer is kept whole.
    """
    reply = parse_reply(
        "**Thought:** route it\n**Action:** delegate\nAgent: `cartographer`\nInstruction: draw"
    )
    assert (reply.thought, reply.action, reply.agent, reply.instruction) == (
        "route it",
        "delegate",
        "cartographer",
        "draw",
    )
    multi = parse_reply("Thought: ok\nAction: finish\nAnswer: line one\nline two")
    assert multi.answer == "line one\nline two"


@pytest.mark.parametrize(
    ("text", "verdict"),
    [
        ("Looks good.\nVERDICT: APPROVE", "approve"),
        ("verdict: revise: more classes", "revise"),
        ("No verdict given", "none"),
    ],
)
def test_parse_verdict(text, verdict):
    """
    Check that reviewer verdicts are parsed into approve, revise or none.

    :param text: Reviewer reply text
    :param verdict: Expected verdict
    """
    assert parse_verdict(text) == verdict
