import pytest

from agent_frameworks.mrkl import MRKLAgent, parse_route, repair_route

from .conftest import text_response

STYLE = "colormap: YlOrRd\nscheme: quantiles\nclasses: 5\nlog_scale: no"


def test_parse_route_keeps_first_occurrence_order():
    """
    Check that a route keeps known modules in first-occurrence order.
    """
    text = (
        "1. data_acquisition\n2. data_processing\n3. **knowledge**\n4. visualization\n5. knowledge"
    )
    assert parse_route(text) == [
        "data_acquisition",
        "data_processing",
        "knowledge",
        "visualization",
    ]


@pytest.mark.parametrize(
    ("route", "expected"),
    [
        (
            ["data_acquisition", "data_processing", "visualization"],
            ["data_acquisition", "data_processing", "visualization"],
        ),
        # visualization first: its prerequisites are inserted ahead of it
        (
            ["visualization", "knowledge"],
            ["data_acquisition", "data_processing", "visualization", "knowledge"],
        ),
        # the router forgot the map entirely
        (["knowledge"], ["knowledge", "data_acquisition", "data_processing", "visualization"]),
        ([], ["data_acquisition", "data_processing", "visualization"]),
    ],
)
def test_repair_route(route, expected):
    """
    Check that a route is repaired so the map modules run in order.

    :param route: Route proposed by the router
    :param expected: Repaired route
    """
    assert repair_route(route) == expected


def test_happy_path(make_llm, toolkit, tmp_path):
    """
    Check that a full run draws the map and grounds the knowledge module in the numbers.

    :param make_llm: Factory for an LLM backed by a scripted client
    :param toolkit: Fake census toolkit
    :param tmp_path: Temporary directory from pytest
    """
    llm, client = make_llm(
        {
            "router": [
                text_response("data_acquisition\ndata_processing\nvisualization\nknowledge")
            ],
            "cartography": [text_response(STYLE)],
            "demographer": [text_response("Density concentrates on the coasts.")],
        }
    )
    result = MRKLAgent(llm=llm, toolkit=toolkit, log_dir=tmp_path, echo=False).run()
    assert result.success
    assert result.output_path.exists()
    assert result.steps == ["data_acquisition", "data_processing", "visualization", "knowledge"]
    assert "coasts" in result.summary
    # The knowledge module is grounded in the computed numbers.
    knowledge_prompt = client.requests[-1]["messages"][0]["content"]
    assert "Computed density summary" in knowledge_prompt
    assert "route_repaired" not in result.trace.kinds()


def test_router_mistake_is_repaired_symbolically(make_llm, toolkit):
    """
    Check that a route missing prerequisites is repaired without another LLM call.

    :param make_llm: Factory for an LLM backed by a scripted client
    :param toolkit: Fake census toolkit
    """
    llm, _ = make_llm(
        {
            "router": [text_response("1. visualization")],
            "cartography": [text_response(STYLE)],
        }
    )
    result = MRKLAgent(llm=llm, toolkit=toolkit, log_dir=None, echo=False).run()
    assert result.success
    assert "route_repaired" in result.trace.kinds()
    assert result.extra["route"] == ["data_acquisition", "data_processing", "visualization"]


def test_module_failure_stops_the_pipeline(make_llm, toolkit):
    """
    Check that a failing module stops the pipeline with no further LLM calls.

    :param make_llm: Factory for an LLM backed by a scripted client
    :param toolkit: Fake census toolkit
    """

    def broken():
        """
        Fail as a timed-out boundary download would.

        :raises TimeoutError: always
        """
        raise TimeoutError("boundary download timed out")

    toolkit.fetch_boundaries = broken
    llm, client = make_llm(
        {"router": [text_response("data_acquisition\ndata_processing\nvisualization")]}
    )
    result = MRKLAgent(llm=llm, toolkit=toolkit, log_dir=None, echo=False).run()
    assert not result.success
    assert "data_acquisition failed: TimeoutError" in result.summary
    assert len(client.requests) == 1  # no further LLM calls after the failure
