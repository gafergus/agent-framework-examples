from agent_frameworks.multi_agent import MultiAgentTeam, parse_verdict

from .conftest import text_response, tool_response

ORCHESTRATOR = "You are the orchestrator"


def specialist(name):
    """
    Build the system prompt prefix for a specialist.

    :param name: Name of the specialist
    :return: The prompt prefix that routes requests to that specialist
    """
    return f"You are the {name}"


def delegate(agent, instruction):
    """
    Build an orchestrator response that delegates to a specialist.

    :param agent: Name of the specialist
    :param instruction: Instruction for the specialist
    :return: A fake tool use response
    """
    return tool_response(("delegate", {"agent": agent, "instruction": instruction}))


def happy_script():
    """
    Build the scripted responses for a full run with one review revision.

    :return: Map of system prompt substring to queued responses
    """
    return {
        ORCHESTRATOR: [
            delegate("data_engineer", "Load population and boundaries."),
            delegate("gis_analyst", "Compute density without AK, HI, PR; summarise it."),
            delegate("cartographer", "Render the map. Data is heavily skewed."),
            delegate("reviewer", "Review the map."),
            delegate("cartographer", "Reviewer feedback: use a log scale. Re-render."),
            delegate("reviewer", "Review the revised map."),
            text_response("Done: the map is approved; density peaks in the northeast."),
        ],
        specialist("data_engineer"): [
            # both loads in one turn: parallel tool use
            tool_response(("load_population", {}), ("load_boundaries", {})),
            text_response("Stored population and boundaries."),
        ],
        specialist("gis_analyst"): [
            tool_response(("compute_density", {"exclude_states": ["ak", "HI", "PR"]})),
            tool_response(("summarize_density", {})),
            text_response("Density stored; very skewed."),
        ],
        specialist("cartographer"): [
            tool_response(
                (
                    "render_map",
                    {
                        "colormap": "Blues",
                        "scheme": "equal_interval",
                        "classes": 5,
                        "log_scale": False,
                    },
                )
            ),
            text_response("Rendered."),
            tool_response(
                (
                    "render_map",
                    {"colormap": "YlOrRd", "scheme": "quantiles", "classes": 6, "log_scale": True},
                )
            ),
            text_response("Re-rendered with a log scale."),
        ],
        specialist("reviewer"): [
            tool_response(("inspect_map", {})),
            text_response("Equal intervals hide the skew.\nVERDICT: REVISE: use a log scale"),
            tool_response(("inspect_map", {})),
            text_response("Good.\nVERDICT: APPROVE"),
        ],
    }


def test_orchestration_with_review_loop(make_llm, toolkit, tmp_path):
    """
    Check that a full run delegates, revises after review and draws the approved map.

    :param make_llm: Factory for an LLM backed by a scripted client
    :param toolkit: Fake census toolkit
    :param tmp_path: Temporary directory from pytest
    """
    llm, client = make_llm(happy_script())
    team = MultiAgentTeam(llm=llm, toolkit=toolkit, log_dir=tmp_path, echo=False)
    result = team.run()

    assert result.success
    assert result.output_path.exists()
    assert result.steps == [
        "data_engineer",
        "gis_analyst",
        "cartographer",
        "reviewer",
        "cartographer",
        "reviewer",
    ]
    assert result.extra == {"reviewer_verdict": "approve", "delegations": 6}
    assert "northeast" in result.summary
    assert client.remaining() == {}
    assert team.workspace.artifacts["excluded_states"] == ["AK", "HI", "PR"]
    assert team.workspace.artifacts["map_style"].log_scale is True


def test_each_specialist_starts_with_an_isolated_context(make_llm, toolkit):
    """
    Check that each delegation starts a fresh context and each agent sees only its tools.

    :param make_llm: Factory for an LLM backed by a scripted client
    :param toolkit: Fake census toolkit
    """
    llm, client = make_llm(happy_script())
    MultiAgentTeam(llm=llm, toolkit=toolkit, log_dir=None, echo=False).run()

    cartographer_requests = [
        request for request in client.requests if specialist("cartographer") in request["system"]
    ]
    second_run_first_request = cartographer_requests[2]["messages"]
    assert len(second_run_first_request) == 1  # only the new instruction
    assert "Reviewer feedback: use a log scale" in second_run_first_request[0]["content"]
    # The cartographer only ever sees its own tool.
    assert [tool["name"] for tool in cartographer_requests[0]["tools"]] == ["render_map"]
    # The orchestrator only ever sees the delegate tool.
    orchestrator = [request for request in client.requests if ORCHESTRATOR in request["system"]]
    assert {tool["name"] for request in orchestrator for tool in request["tools"]} == {"delegate"}


def test_parallel_tool_results_return_in_one_message(make_llm, toolkit):
    """
    Check that parallel tool results return in one user message in call order.

    :param make_llm: Factory for an LLM backed by a scripted client
    :param toolkit: Fake census toolkit
    """
    llm, client = make_llm(happy_script())
    MultiAgentTeam(llm=llm, toolkit=toolkit, log_dir=None, echo=False).run()

    engineer = [
        request for request in client.requests if specialist("data_engineer") in request["system"]
    ]
    follow_up = engineer[1]["messages"]
    assert [message["role"] for message in follow_up] == ["user", "assistant", "user"]
    results = follow_up[2]["content"]
    assert [tool_result["type"] for tool_result in results] == ["tool_result", "tool_result"]
    tool_ids = [block.id for block in follow_up[1]["content"] if block.type == "tool_use"]
    assert [tool_result["tool_use_id"] for tool_result in results] == tool_ids


def test_tool_definitions_are_strict():
    """
    Check that every tool definition is strict and forbids extra properties.
    """
    team = MultiAgentTeam(llm=object(), log_dir=None, echo=False)
    for member in team.specialists.values():
        for tool in member.tools:
            definition = tool.definition()
            assert definition["strict"] is True
            assert definition["input_schema"]["additionalProperties"] is False


def test_tool_error_is_returned_to_the_agent(make_llm, toolkit):
    """
    Check that a tool error is returned to the agent as an error result.

    :param make_llm: Factory for an LLM backed by a scripted client
    :param toolkit: Fake census toolkit
    """
    llm, client = make_llm(
        {
            ORCHESTRATOR: [delegate("gis_analyst", "Compute density."), text_response("Stopping.")],
            specialist("gis_analyst"): [
                tool_response(("compute_density", {"exclude_states": []})),
                text_response("I need the data first."),
            ],
        }
    )
    result = MultiAgentTeam(llm=llm, toolkit=toolkit, log_dir=None, echo=False).run()
    assert not result.success
    error = [
        request for request in client.requests if specialist("gis_analyst") in request["system"]
    ][1]
    tool_result = error["messages"][-1]["content"][0]
    assert tool_result["is_error"] is True
    assert "the data_engineer produces it" in tool_result["content"]


def test_unknown_tool_is_an_error_result(make_llm, toolkit):
    """
    Check that calling another specialist's tool returns an error result.

    :param make_llm: Factory for an LLM backed by a scripted client
    :param toolkit: Fake census toolkit
    """
    llm, client = make_llm(
        {
            ORCHESTRATOR: [delegate("reviewer", "Review."), text_response("Stopping.")],
            specialist("reviewer"): [tool_response(("render_map", {})), text_response("Oops.")],
        }
    )
    MultiAgentTeam(llm=llm, toolkit=toolkit, log_dir=None, echo=False).run()
    reviewer = [
        request for request in client.requests if specialist("reviewer") in request["system"]
    ][1]
    assert "Unknown tool render_map" in reviewer["messages"][-1]["content"][0]["content"]


def test_delegation_budget(make_llm, toolkit):
    """
    Check that delegations past the budget are refused with an error result.

    :param make_llm: Factory for an LLM backed by a scripted client
    :param toolkit: Fake census toolkit
    """
    llm, client = make_llm(
        {
            ORCHESTRATOR: [
                delegate("data_engineer", "Load."),
                delegate("data_engineer", "Again."),
                text_response("Out of budget."),
            ],
            specialist("data_engineer"): [text_response("Nothing to load.")],
        }
    )
    result = MultiAgentTeam(
        llm=llm, toolkit=toolkit, log_dir=None, echo=False, max_delegations=1
    ).run()
    assert result.steps == ["data_engineer"]
    last = client.requests[-1]["messages"][-1]["content"][0]
    assert last["is_error"] and "Delegation budget used up" in last["content"]


def test_orchestrator_turn_limit(make_llm, toolkit):
    """
    Check that the run fails when the orchestrator uses all its turns.

    :param make_llm: Factory for an LLM backed by a scripted client
    :param toolkit: Fake census toolkit
    """
    llm, _ = make_llm(
        {
            ORCHESTRATOR: [delegate("data_engineer", "Load.")] * 3,
            specialist("data_engineer"): [text_response("ok")] * 3,
        }
    )
    result = MultiAgentTeam(
        llm=llm, toolkit=toolkit, log_dir=None, echo=False, max_delegations=1
    ).run()
    assert not result.success
    assert "orchestrator used all 3 turns" in result.summary


def test_parse_verdict():
    """
    Check that reviewer verdicts are parsed into approve, revise or none.
    """
    assert parse_verdict("fine\nVERDICT: APPROVE") == "approve"
    assert parse_verdict("VERDICT: REVISE: more classes") == "revise"
    assert parse_verdict("no verdict") == "none"
