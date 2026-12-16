import os

import pytest

from agent_frameworks.census import (
    CensusToolkit,
    compute_density,
    fetch_boundaries,
    fetch_population,
)

# Opt-in: RUN_LIVE_TESTS=1 uv run pytest -m live
pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1"),
]


def test_real_boundaries_and_density():
    """
    Check real boundaries and population give plausible state densities.
    """
    gdf = compute_density(fetch_population(), fetch_boundaries())
    assert len(gdf) == 49  # 48 contiguous states + DC
    by_code = gdf.set_index("STUSPS")["density"]
    assert 400 < by_code["NJ"] < 550  # Census reports about 488 people/km² of land
    assert by_code["WY"] < 3


@pytest.mark.skipif(not os.getenv("CENSUS_API_KEY"), reason="needs CENSUS_API_KEY")
def test_real_census_api_matches_snapshot():
    """
    Check the real Census API returns all states, DC and Puerto Rico.
    """
    live = fetch_population(os.environ["CENSUS_API_KEY"])
    assert len(live) == 52
    assert "live" in live.attrs["source"]


@pytest.mark.skipif(not os.getenv("ANTHROPIC_API_KEY"), reason="needs ANTHROPIC_API_KEY")
def test_real_react_agent(tmp_path):
    """
    Check the ReAct agent draws a map with the real model and data.

    :param tmp_path: Temporary directory from pytest
    """
    from agent_frameworks.react import ReActAgent

    agent = ReActAgent(toolkit=CensusToolkit(tmp_path), log_dir=tmp_path, echo=False)
    assert agent.run().success
