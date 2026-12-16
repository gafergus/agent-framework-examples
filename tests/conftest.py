"""Shared fixtures: synthetic census data and a scripted stand-in for the Anthropic client.

No test here touches the network. Maps are really rendered (into tmp_path), so the
plotting path is exercised end to end.
"""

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
    df = pd.DataFrame(
        [(fips, name, pop) for _, fips, name, pop, _ in STATES],
        columns=["state", "name", "population"],
    )
    df.attrs["source"] = "synthetic test data"
    return df


def make_boundaries() -> gpd.GeoDataFrame:
    rows, x = [], -120.0
    for code, fips, name, _, side in STATES:
        geometry = box(x, 35.0, x + side, 35.0 + side)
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
        x += side + 0.5
    return gpd.GeoDataFrame(rows, crs="EPSG:4269")


class FakeToolkit(CensusToolkit):
    """The real toolkit with the two network calls replaced by synthetic data."""

    def __init__(self, output_dir: Path):
        super().__init__(output_dir=output_dir)
        self.fetches: list[str] = []

    def fetch_population(self) -> pd.DataFrame:
        self.fetches.append("population")
        return make_population()

    def fetch_boundaries(self) -> gpd.GeoDataFrame:
        self.fetches.append("boundaries")
        return make_boundaries()


# --------------------------------------------------------------------------- fake LLM

_ids = itertools.count(1)


def text_response(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
        stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=100, output_tokens=20),
    )


def tool_response(*calls: tuple[str, dict[str, Any]], text: str = "") -> SimpleNamespace:
    """A response that calls one or more tools (several calls = parallel tool use)."""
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
    """Stands in for ``anthropic.Anthropic``; replays queued responses.

    ``routes`` maps a substring of the system prompt to a queue of responses, so each
    agent in a multi-agent run draws from its own script. With one route keyed ``""``
    every request draws from the same queue.
    """

    def __init__(self, routes: dict[str, list[Any]]):
        self.routes = {key: list(queue) for key, queue in routes.items()}
        self.requests: list[dict[str, Any]] = []
        create: Callable[..., Any] = self._create
        self.messages = SimpleNamespace(create=create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=create))

    def _create(self, **kwargs: Any) -> Any:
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
        return {key: len(queue) for key, queue in self.routes.items() if queue}


@pytest.fixture
def toolkit(tmp_path: Path) -> FakeToolkit:
    return FakeToolkit(tmp_path / "outputs")


@pytest.fixture
def make_llm() -> Callable[[dict[str, list[Any]]], tuple[LLM, ScriptedClient]]:
    def factory(routes: dict[str, list[Any]]) -> tuple[LLM, ScriptedClient]:
        client = ScriptedClient(routes)
        return LLM(client=client, model="claude-opus-5-5"), client

    return factory


@pytest.fixture(autouse=True)
def _no_real_credentials(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make sure no offline test can reach a real API with the developer's keys."""
    if request.node.get_closest_marker("live"):
        return
    for var in ("ANTHROPIC_API_KEY", "CENSUS_API_KEY", "ANTHROPIC_MODEL", "ANTHROPIC_EFFORT"):
        monkeypatch.delenv(var, raising=False)
    # A developer's .env must not leak keys back in.
    monkeypatch.setattr("agent_frameworks.llm.load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr("agent_frameworks.__main__.load_dotenv", lambda *a, **k: None)
