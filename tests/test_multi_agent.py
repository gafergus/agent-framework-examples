"""The tool-use orchestrator: delegation, isolation, parallel calls, review loop, budgets."""

from agent_frameworks.multi_agent import MultiAgentTeam, parse_verdict

from .conftest import text_response, tool_response

ORCH = "You are the orchestrator"


def specialist(name):
    return f"You are the {name}"


def delegate(agent, instruction):
    return tool_response(("delegate", {"agent": agent, "instruction": instruction}))


def happy_script():
    return {
        ORCH: [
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
    llm, client = make_llm(happy_script())
    MultiAgentTeam(llm=llm, toolkit=toolkit, log_dir=None, echo=False).run()

    carto = [r for r in client.requests if specialist("cartographer") in r["system"]]
    second_run_first_request = carto[2]["messages"]
    assert len(second_run_first_request) == 1  # only the new instruction
    assert "Reviewer feedback: use a log scale" in second_run_first_request[0]["content"]
    # The cartographer only ever sees its own tool.
    assert [t["name"] for t in carto[0]["tools"]] == ["render_map"]
    # The orchestrator only ever sees the delegate tool.
    orchestrator = [r for r in client.requests if ORCH in r["system"]]
    assert {t["name"] for r in orchestrator for t in r["tools"]} == {"delegate"}


def test_parallel_tool_results_return_in_one_message(make_llm, toolkit):
    llm, client = make_llm(happy_script())
    MultiAgentTeam(llm=llm, toolkit=toolkit, log_dir=None, echo=False).run()

    engineer = [r for r in client.requests if specialist("data_engineer") in r["system"]]
    follow_up = engineer[1]["messages"]
    assert [m["role"] for m in follow_up] == ["user", "assistant", "user"]
    results = follow_up[2]["content"]
    assert [r["type"] for r in results] == ["tool_result", "tool_result"]
    tool_ids = [b.id for b in follow_up[1]["content"] if b.type == "tool_use"]
    assert [r["tool_use_id"] for r in results] == tool_ids


def test_tool_definitions_are_strict():
    team = MultiAgentTeam(llm=object(), log_dir=None, echo=False)
    for spec in team.specialists.values():
        for tool in spec.tools:
            definition = tool.definition()
            assert definition["strict"] is True
            assert definition["input_schema"]["additionalProperties"] is False


def test_tool_error_is_returned_to_the_agent(make_llm, toolkit):
    llm, client = make_llm(
        {
            ORCH: [delegate("gis_analyst", "Compute density."), text_response("Stopping.")],
            specialist("gis_analyst"): [
                tool_response(("compute_density", {"exclude_states": []})),
                text_response("I need the data first."),
            ],
        }
    )
    result = MultiAgentTeam(llm=llm, toolkit=toolkit, log_dir=None, echo=False).run()
    assert not result.success
    error = [r for r in client.requests if specialist("gis_analyst") in r["system"]][1]
    tool_result = error["messages"][-1]["content"][0]
    assert tool_result["is_error"] is True
    assert "the data_engineer produces it" in tool_result["content"]


def test_unknown_tool_is_an_error_result(make_llm, toolkit):
    llm, client = make_llm(
        {
            ORCH: [delegate("reviewer", "Review."), text_response("Stopping.")],
            specialist("reviewer"): [tool_response(("render_map", {})), text_response("Oops.")],
        }
    )
    MultiAgentTeam(llm=llm, toolkit=toolkit, log_dir=None, echo=False).run()
    reviewer = [r for r in client.requests if specialist("reviewer") in r["system"]][1]
    assert "Unknown tool render_map" in reviewer["messages"][-1]["content"][0]["content"]


def test_delegation_budget(make_llm, toolkit):
    llm, client = make_llm(
        {
            ORCH: [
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
    llm, _ = make_llm(
        {
            ORCH: [delegate("data_engineer", "Load.")] * 3,
            specialist("data_engineer"): [text_response("ok")] * 3,
        }
    )
    result = MultiAgentTeam(
        llm=llm, toolkit=toolkit, log_dir=None, echo=False, max_delegations=1
    ).run()
    assert not result.success
    assert "orchestrator used all 3 turns" in result.summary


def test_parse_verdict():
    assert parse_verdict("fine\nVERDICT: APPROVE") == "approve"
    assert parse_verdict("VERDICT: REVISE: more classes") == "revise"
    assert parse_verdict("no verdict") == "none"
