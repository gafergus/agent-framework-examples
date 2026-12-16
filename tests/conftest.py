from __future__ import annotations

import itertools
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from agent_frameworks.census import CensusToolkit
from agent_frameworks.llm import LLM

# code, FIPS, name, population, side length of a square "state" in degrees
STATES = [
    ("AA", "01", "Alpha", 9_000_000, 1.0),
    ("BB", "02", "Bravo", 4_000_000, 2.0),
    ("CC", "03", "Charlie", 2_000_000, 3.0),
    ("DD", "04", "Delta", 1_000_000, 4.0),
    ("EE", "05", "Echo", 800_000, 5.0),
    ("FF", "06", "Foxtrot", 500_000, 6.0),
    ("GG", "07", "Golf", 300_000, 7.0),
    ("AK", "08", "Alaska", 700_000, 20.0),
    ("PR", "72", "Puerto Rico", 3_200_000, 1.0),
]


def make_population() -> pd.DataFrame:
    """
    Build a synthetic population table for the test states.

    :return: A DataFrame with state FIPS, name and population columns
    """
    df = pd.DataFrame(
        [(fips, name, population) for _, fips, name, population, _ in STATES],
        columns=["state", "name", "population"],
    )
    df.attrs["source"] = "synthetic test data"
    return df


def make_boundaries() -> gpd.GeoDataFrame:
    """
    Build square synthetic state boundaries laid out side by side.

    :return: A GeoDataFrame with state codes, names, land area and geometry
    """
    rows, left_edge = [], -120.0
    for code, fips, name, _, side in STATES:
        geometry = box(left_edge, 35.0, left_edge + side, 35.0 + side)
        # ALAND in square metres; 1 degree here is treated as 100 km.
        rows.append(
            {
                "STATEFP": fips,
                "STUSPS": code,
                "NAME": name,
                "ALAND": (side * 100_000) ** 2,
                "geometry": geometry,
            }
        )
        left_edge += side + 0.5
    return gpd.GeoDataFrame(rows, crs="EPSG:4269")


class FakeToolkit(CensusToolkit):
    """
    The real census toolkit with the two network calls replaced by synthetic data.
    """

    def __init__(self, output_dir: Path):
        """
        Initialize the toolkit and an empty record of fetches.

        :param output_dir: Directory where maps and data are written
        """
        super().__init__(output_dir=output_dir)
        self.fetches: list[str] = []

    def fetch_population(self) -> pd.DataFrame:
        """
        Record the fetch and return synthetic population data.

        :return: The synthetic population DataFrame
        """
        self.fetches.append("population")
        return make_population()

    def fetch_boundaries(self) -> gpd.GeoDataFrame:
        """
        Record the fetch and return synthetic state boundaries.

        :return: The synthetic boundaries GeoDataFrame
        """
        self.fetches.append("boundaries")
        return make_boundaries()


_ids = itertools.count(1)


def text_response(text: str) -> SimpleNamespace:
    """
    Build a fake model response that ends the turn with plain text.

    :param text: Text of the reply
    :return: A response object shaped like an Anthropic message
    """
    return SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
        stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=100, output_tokens=20),
    )


def tool_response(*calls: tuple[str, dict[str, Any]], text: str = "") -> SimpleNamespace:
    """
    Build a fake model response that calls one or more tools.

    :param calls: Pairs of tool name and tool input; several pairs mean parallel tool use
    :param text: Optional text sent before the tool calls
    :return: A response object shaped like an Anthropic message
    """
    content: list[Any] = []
    if text:
        content.append(SimpleNamespace(type="text", text=text))
    for name, arguments in calls:
        content.append(
            SimpleNamespace(type="tool_use", id=f"toolu_{next(_ids)}", name=name, input=arguments)
        )
    return SimpleNamespace(
        content=content,
        stop_reason="tool_use",
        usage=SimpleNamespace(input_tokens=100, output_tokens=20),
    )


class ScriptedClient:
    """
    Stand-in for the Anthropic client that replays queued responses.
    Routes map a substring of the system prompt to a queue of responses,
    so each agent in a multi-agent run draws from its own script.
    """

    def __init__(self, routes: dict[str, list[Any]]):
        """
        Initialize the client with its response queues.

        :param routes: Map of system prompt substring to a list of queued responses
        """
        self.routes: dict[str, list[Any]] = {key: list(queue) for key, queue in routes.items()}
        self.requests: list[dict[str, Any]] = []
        create: Callable[..., Any] = self._create
        self.messages: SimpleNamespace = SimpleNamespace(create=create)
        self.beta: SimpleNamespace = SimpleNamespace(messages=SimpleNamespace(create=create))

    def _create(self, **kwargs: Any) -> Any:
        """
        Record the request and return the next response for the matching route.

        :param kwargs: Request arguments as sent to messages.create
        :return: The next queued response
        :raises AssertionError: when no route matches or its queue is empty
        """
        # Snapshot the message list: agents keep appending to the same list object.
        self.requests.append({**kwargs, "messages": list(kwargs.get("messages", []))})
        system = kwargs.get("system", "")
        for key, queue in self.routes.items():
            if key in system:
                if not queue:
                    raise AssertionError(f"Script for {key!r} ran out of responses")
                return queue.pop(0)
        raise AssertionError(f"No script matches system prompt: {system[:80]!r}")

    def remaining(self) -> dict[str, int]:
        """
        Count the responses still queued on each route.

        :return: Map of route to number of unused responses
        """
        return {key: len(queue) for key, queue in self.routes.items() if queue}


@pytest.fixture
def toolkit(tmp_path: Path) -> FakeToolkit:
    """
    Provide a fake toolkit that writes into a temporary folder.

    :param tmp_path: Temporary directory from pytest
    :return: A FakeToolkit instance
    """
    return FakeToolkit(tmp_path / "outputs")


@pytest.fixture
def make_llm() -> Callable[[dict[str, list[Any]]], tuple[LLM, ScriptedClient]]:
    """
    Provide a factory that builds an LLM backed by a scripted client.

    :return: A function that takes routes and returns the LLM and its client
    """

    def factory(routes: dict[str, list[Any]]) -> tuple[LLM, ScriptedClient]:
        """
        Build an LLM wrapper around a scripted client.

        :param routes: Map of system prompt substring to a list of queued responses
        :return: The LLM and the scripted client
        """
        client = ScriptedClient(routes)
        return LLM(client=client, model="claude-opus-5-5"), client

    return factory


@pytest.fixture(autouse=True)
def _no_real_credentials(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Remove real API keys and .env loading from every offline test.

    :param request: Pytest request for the current test
    :param monkeypatch: Pytest fixture to patch the environment
    """
    if request.node.get_closest_marker("live"):
        return
    for env_var in ("ANTHROPIC_API_KEY", "CENSUS_API_KEY", "ANTHROPIC_MODEL", "ANTHROPIC_EFFORT"):
        monkeypatch.delenv(env_var, raising=False)
    # A developer's .env must not leak keys back in.
    monkeypatch.setattr("agent_frameworks.llm.load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setattr("agent_frameworks.__main__.load_dotenv", lambda *args, **kwargs: None)
