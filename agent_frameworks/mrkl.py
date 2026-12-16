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
    """
    Read module names from the router's reply.

    :param text: Raw router reply
    :return: Module names in the order they first appear
    """
    route: list[str] = []
    for line in text.splitlines():
        hits = sorted((line.find(name), name) for name in MODULES if name in line)
        for _, name in hits:
            if name not in route:
                route.append(name)
    return route


def repair_route(route: list[str], required: tuple[str, ...] = ("visualization",)) -> list[str]:
    """
    Make the route executable by adding missing prerequisites, keeping the router's order.

    :param route: Module names proposed by the router
    :param required: Modules that must run even if the router left them out
    :return: Module names in an order that respects REQUIRES
    """
    fixed: list[str] = []

    def place(name: str) -> None:
        """
        Add a module to the route after its prerequisites.

        :param name: Module name to place
        """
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
    """
    MRKL agent that routes the task through expert modules to build a population density map.
    The LLM router proposes the module order and a symbolic check adds any missing
    prerequisites. Modules are symbolic (data), neural (knowledge) or mixed (visualization).
    Based on Karpas et al., "MRKL Systems: A modular, neuro-symbolic architecture" (2022).
    """

    framework = "MRKL"

    def __init__(
        self,
        llm: LLM | None = None,
        toolkit: CensusToolkit | None = None,
        log_dir: str | Path | None = "logs",
        echo: bool = True,
    ):
        """
        Initialize the MRKL agent.

        :param llm: Model client; a default LLM is created when omitted
        :param toolkit: Census data and mapping tools; a default toolkit is created when omitted
        :param log_dir: Directory for the trace log, or None to skip writing it
        :param echo: Whether to print each trace step
        """
        self.llm: LLM = llm or LLM()
        self.toolkit: CensusToolkit = toolkit or CensusToolkit()
        self.trace: Trace = Trace("mrkl", log_dir, echo)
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

    def route(self, task: str) -> list[str]:
        """
        Ask the router for a module order and repair it if needed.

        :param task: Task description given to the router
        :return: Module names to run, in order
        """
        modules = "\n".join(f"- {name}: {desc}" for name, desc in MODULES.items())
        reply = self.llm.ask(ROUTER_SYSTEM, ROUTER_PROMPT.format(task=task, modules=modules), 1000)
        proposed = parse_route(reply)
        plan = repair_route(proposed)
        self.trace.add("route", " -> ".join(proposed) or "(no modules recognised)", actor="router")
        if plan != proposed:
            self.trace.add("route_repaired", " -> ".join(plan), actor="symbolic check")
        return plan

    def data_acquisition(self, task: str) -> str:
        """
        Fetch population and state boundaries into memory.

        :param task: Task description (unused)
        :return: A short report of the rows and polygons loaded
        """
        self.memory["population"] = self.toolkit.fetch_population()
        self.memory["boundaries"] = self.toolkit.fetch_boundaries()
        source = self.memory["population"].attrs.get("source", "census")
        return (
            f"Population rows: {len(self.memory['population'])} ({source}); "
            f"boundary polygons: {len(self.memory['boundaries'])}."
        )

    def data_processing(self, task: str) -> str:
        """
        Join the data and compute population density.

        :param task: Task description (unused)
        :return: A summary of the density values
        """
        self.memory["density"] = self.toolkit.compute_density(
            self.memory["population"], self.memory["boundaries"]
        )
        return f"Density summary: {density_summary(self.memory['density'])}"

    def visualization(self, task: str) -> str:
        """
        Ask the LLM for a map style and render the choropleth.

        :param task: Task description (unused)
        :return: The saved map path and style
        """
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
        """
        Ask the LLM to explain the main density pattern.

        :param task: Task description given to the model
        :return: The model's answer
        """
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

    def run(self, task: str = DEFAULT_TASK) -> AgentResult:
        """
        Route the task and run each module in order, stopping at the first failure.

        :param task: Task description
        :return: Result with success flag, output path, modules run and trace
        """
        plan = self.route(task)
        executed: list[str] = []
        error = ""
        for name in plan:
            try:
                output = self.modules[name](task)
            except Exception as exc:  # later modules depend on this one, so stop here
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
