"""MRKL: a router sends the task through specialised expert modules.

A neural router (the LLM) proposes the order of modules. A symbolic check then
repairs the plan if it breaks a dependency, because the modules themselves are
deterministic code that cannot run on data that does not exist yet. Some modules
are symbolic (data acquisition, processing), some neural (domain knowledge), and
one is mixed (visualisation: the LLM picks the style, code draws the map).

Karpas et al., "MRKL Systems: A modular, neuro-symbolic architecture" (2022).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from .census import STYLE_FORMAT, CensusToolkit, MapStyle, density_summary, parse_map_style
from .llm import LLM
from .trace import AgentResult, Trace

DEFAULT_TASK = (
    "Create a choropleth map of population density for the contiguous US states, and explain "
    "the main pattern a reader should notice."
)

MODULES = {
    "data_acquisition": "Fetches population and state boundaries (symbolic).",
    "data_processing": "Joins the data and computes population density (symbolic).",
    "visualization": "Chooses a map style with the LLM and renders the choropleth (mixed).",
    "knowledge": "Answers domain questions about census data and density patterns (neural).",
}

# Each module may only run after the modules it lists here.
REQUIRES = {
    "data_acquisition": [],
    "data_processing": ["data_acquisition"],
    "visualization": ["data_processing"],
    "knowledge": [],
}

ROUTER_SYSTEM = "You are the router of a MRKL system. Be concise."
ROUTER_PROMPT = """Task: {task}

Modules:
{modules}

List the modules to run, in order, one module name per line. A module may appear once."""


def parse_route(text: str) -> list[str]:
    """Module names in the order they first appear in the router's reply."""
    route: list[str] = []
    for line in text.splitlines():
        hits = sorted((line.find(name), name) for name in MODULES if name in line)
        for _, name in hits:
            if name not in route:
                route.append(name)
    return route


def repair_route(route: list[str], required: tuple[str, ...] = ("visualization",)) -> list[str]:
    """Make the route executable: add missing prerequisites, keep the router's order otherwise."""
    fixed: list[str] = []

    def place(name: str) -> None:
        if name in fixed:
            return
        for dependency in REQUIRES[name]:
            place(dependency)
        fixed.append(name)

    for name in route:
        place(name)
    for name in required:
        place(name)
    return fixed


class MRKLAgent:
    framework = "MRKL"

    def __init__(
        self,
        llm: LLM | None = None,
        toolkit: CensusToolkit | None = None,
        log_dir: str | Path | None = "logs",
        echo: bool = True,
    ):
        self.llm = llm or LLM()
        self.toolkit = toolkit or CensusToolkit()
        self.trace = Trace("mrkl", log_dir, echo)
        self.memory: dict[str, Any] = {
            "population": None,
            "boundaries": None,
            "density": None,
            "output_path": None,
            "knowledge": [],
        }
        self.modules: dict[str, Callable[[str], str]] = {
            "data_acquisition": self.data_acquisition,
            "data_processing": self.data_processing,
            "visualization": self.visualization,
            "knowledge": self.knowledge,
        }

    # ------------------------------------------------------------------ router

    def route(self, task: str) -> list[str]:
        modules = "\n".join(f"- {name}: {desc}" for name, desc in MODULES.items())
        reply = self.llm.ask(ROUTER_SYSTEM, ROUTER_PROMPT.format(task=task, modules=modules), 1000)
        proposed = parse_route(reply)
        plan = repair_route(proposed)
        self.trace.add("route", " -> ".join(proposed) or "(no modules recognised)", actor="router")
        if plan != proposed:
            self.trace.add("route_repaired", " -> ".join(plan), actor="symbolic check")
        return plan

    # ------------------------------------------------------------------ modules

    def data_acquisition(self, task: str) -> str:
        self.memory["population"] = self.toolkit.fetch_population()
        self.memory["boundaries"] = self.toolkit.fetch_boundaries()
        source = self.memory["population"].attrs.get("source", "census")
        return (
            f"Population rows: {len(self.memory['population'])} ({source}); "
            f"boundary polygons: {len(self.memory['boundaries'])}."
        )

    def data_processing(self, task: str) -> str:
        self.memory["density"] = self.toolkit.compute_density(
            self.memory["population"], self.memory["boundaries"]
        )
        return f"Density summary: {density_summary(self.memory['density'])}"

    def visualization(self, task: str) -> str:
        summary = density_summary(self.memory["density"])
        reply = self.llm.ask(
            "You are a cartography expert. Answer only in the requested format.",
            f"Choose a choropleth style for population density by state.\nData: {summary}\n\n"
            f"Reply with exactly these four lines:\n{STYLE_FORMAT}",
            1000,
        )
        style = parse_map_style(reply, MapStyle())
        path = self.toolkit.plot(self.memory["density"], "us_population_density_mrkl.png", style)
        self.memory["output_path"] = path
        return f"Map saved to {path} with style {style.as_dict()}."

    def knowledge(self, task: str) -> str:
        grounding = ""
        if self.memory["density"] is not None:
            grounding = f"\nComputed density summary: {density_summary(self.memory['density'])}"
        answer = self.llm.ask(
            "You are a demographer. Give a concise, factual answer in under 150 words.",
            f"Task: {task}{grounding}\n\nWhat pattern in US population density should a reader "
            "of this map notice, and why does it exist?",
            2000,
        )
        self.memory["knowledge"].append(answer)
        return answer

    # ------------------------------------------------------------------ run

    def run(self, task: str = DEFAULT_TASK) -> AgentResult:
        plan = self.route(task)
        executed: list[str] = []
        error = ""
        for name in plan:
            try:
                output = self.modules[name](task)
            except Exception as exc:  # stop the pipeline; later modules depend on this one
                error = f"{name} failed: {type(exc).__name__}: {exc}"
                self.trace.add("error", error, actor=name)
                break
            executed.append(name)
            self.trace.add("module_output", output, actor=name)

        path = self.memory["output_path"]
        success = path is not None and Path(path).exists()
        return AgentResult(
            framework=self.framework,
            success=success,
            output_path=path,
            steps=executed,
            summary=error or "\n\n".join(self.memory["knowledge"]) or "Map created.",
            trace=self.trace,
            extra={"route": plan},
        )
