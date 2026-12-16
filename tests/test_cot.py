from agent_frameworks.census import MapStyle
from agent_frameworks.cot import (
    ChainOfThoughtAgent,
    PlanStep,
    canonical_plan,
    parse_plan,
    plan_is_executable,
)

from .conftest import text_response

PLAN = """Here is my plan.

## Step 1 [analyze]: Understand the requirements
Reasoning: decide what a density map needs.
**Step 2 [fetch_census_data]: Get population**
Reasoning: density needs a numerator.
Step 3 [fetch_boundaries]: Get shapes
Reasoning: and a denominator.
Step 4 [compute_density]: Divide
Reasoning: people per sq km.
Step 5 [create_map]: Draw it
Reasoning: a skewed distribution needs care.
Step 6 [teleport]: not a real operation
"""


def test_parse_plan_reads_operations_titles_and_reasoning():
    """
    Check that a plan is parsed into known operations with titles and reasoning.
    """
    steps = parse_plan(PLAN)
    assert [step.operation for step in steps] == [
        "analyze",
        "fetch_census_data",
        "fetch_boundaries",
        "compute_density",
        "create_map",
    ]
    assert steps[1].title == "Get population"
    assert steps[1].reasoning == "density needs a numerator."


def test_plan_is_executable():
    """
    Check that only complete plans in a valid order are executable.
    """
    assert plan_is_executable(parse_plan(PLAN))
    assert plan_is_executable(canonical_plan())
    reordered = [PlanStep("fetch_boundaries", ""), *canonical_plan()[:1], *canonical_plan()[2:]]
    assert not plan_is_executable(reordered)
    assert not plan_is_executable(canonical_plan() + [PlanStep("create_map", "again")])


def test_happy_path_reasoning_sets_the_map_style(make_llm, toolkit, tmp_path):
    """
    Check that a full run succeeds and the map-step reasoning sets the map style.

    :param make_llm: Factory for an LLM backed by a scripted client
    :param toolkit: Fake census toolkit
    :param tmp_path: Temporary directory from pytest
    """
    style_reasoning = (
        "The data is heavily right-skewed, so classes must follow the data.\n"
        "colormap: magma\nscheme: fisher_jenks\nclasses: 6\nlog_scale: yes"
    )
    llm, client = make_llm(
        {
            "": [
                text_response(PLAN),
                text_response("We need population and area."),
                text_response("Check 50+ rows come back."),
                text_response("Check FIPS codes line up."),
                text_response("Land area, not polygon area."),
                text_response(style_reasoning),
                text_response("The chain met the task; density peaks in the northeast."),
            ]
        }
    )
    agent = ChainOfThoughtAgent(llm=llm, toolkit=toolkit, log_dir=tmp_path, echo=False)
    result = agent.run()

    assert result.success
    assert result.output_path.exists()
    assert agent.style == MapStyle("magma", "fisher_jenks", 6, True)
    assert result.steps == [
        "analyze",
        "fetch_census_data",
        "fetch_boundaries",
        "compute_density",
        "create_map",
    ]
    assert "northeast" in result.summary
    # Reasoning for later steps sees what earlier steps produced.
    map_prompt = client.requests[5]["messages"][0]["content"]
    assert "density summary" in map_prompt
    assert result.trace.kinds().count("reasoning") == 5


def test_unusable_plan_falls_back_to_canonical(make_llm, toolkit):
    """
    Check that an unusable plan is rejected and replaced by the canonical plan.

    :param make_llm: Factory for an LLM backed by a scripted client
    :param toolkit: Fake census toolkit
    """
    llm, _ = make_llm(
        {
            "": [
                text_response("I'll just draw the map.\nStep 1 [create_map]: map"),
                *[text_response("ok") for _ in range(4)],
                text_response("Reflection."),
            ]
        }
    )
    result = ChainOfThoughtAgent(llm=llm, toolkit=toolkit, log_dir=None, echo=False).run()
    assert result.success
    assert "plan_rejected" in result.trace.kinds()
    assert result.extra["plan"] == [step.operation for step in canonical_plan()]


def test_error_stops_the_chain_without_reflection(make_llm, toolkit):
    """
    Check that a failing step stops the chain before reflection.

    :param make_llm: Factory for an LLM backed by a scripted client
    :param toolkit: Fake census toolkit
    """

    def broken():
        """
        Fail as a broken data fetch would.

        :raises RuntimeError: always
        """
        raise RuntimeError("bad data")

    toolkit.fetch_population = broken
    llm, client = make_llm(
        {"": [text_response(PLAN), text_response("think"), text_response("think")]}
    )
    result = ChainOfThoughtAgent(llm=llm, toolkit=toolkit, log_dir=None, echo=False).run()
    assert not result.success
    assert "fetch_census_data failed: RuntimeError: bad data" in result.summary
    assert len(client.requests) == 3  # plan + two step reasonings, no reflection
