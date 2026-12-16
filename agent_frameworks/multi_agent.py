from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .census import (
    COLORMAPS,
    MAP_FIXED_FEATURES,
    SCHEMES,
    CensusToolkit,
    MapStyle,
    density_summary,
    describe_map,
)
from .llm import LLM, text_of
from .trace import AgentResult, Trace

DEFAULT_TASK = (
    "Produce a reviewed choropleth map of population density for the contiguous US states, "
    "and a two-sentence description of what it shows."
)

EMPTY_SCHEMA = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}


@dataclass
class Tool:
    """
    A tool an agent can call through the Messages API.

    :param name: Tool name shown to the model
    :param description: What the tool does, shown to the model
    :param input_schema: JSON schema of the tool input
    :param handler: Function called with the tool input as keyword arguments
    """

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[..., str]

    def definition(self) -> dict[str, Any]:
        """
        Build the tool definition for the Messages API.

        :return: Tool definition dict
        """
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
            "strict": True,
        }


@dataclass
class Workspace:
    """
    Named artifacts the agents share instead of passing data through prompts.

    :param artifacts: Artifacts stored by name
    """

    artifacts: dict[str, Any] = field(default_factory=dict)

    def put(self, name: str, value: Any) -> None:
        """
        Store an artifact.

        :param name: Artifact name
        :param value: Artifact value
        """
        self.artifacts[name] = value

    def get(self, name: str, owner: str) -> Any:
        """
        Read an artifact.

        :param name: Artifact name
        :param owner: Agent that produces the artifact, named in the error message
        :return: The stored artifact
        :raises LookupError: when the artifact is not stored yet
        """
        if name not in self.artifacts:
            raise LookupError(f"'{name}' is not in the workspace yet; the {owner} produces it.")
        return self.artifacts[name]

    def listing(self) -> str:
        """
        List the stored artifact names.

        :return: Comma-separated artifact names, or "(empty)"
        """
        return ", ".join(sorted(self.artifacts)) or "(empty)"


class TurnLimitReached(RuntimeError):
    """
    Raised when an agent uses all its turns without a final answer.
    """


def run_tool_loop(
    llm: LLM,
    *,
    actor: str,
    system: str,
    instruction: str,
    tools: list[Tool],
    trace: Trace,
    max_turns: int,
) -> str:
    """
    Run one agent until it answers without calling a tool.

    :param llm: Model client
    :param actor: Agent name used in the trace
    :param system: System prompt for the agent
    :param instruction: First user message
    :param tools: Tools the agent can call
    :param trace: Trace that records each message and tool call
    :param max_turns: Maximum number of model calls
    :return: The agent's final text
    :raises TurnLimitReached: when the agent does not finish within max_turns
    """
    messages: list[dict[str, Any]] = [{"role": "user", "content": instruction}]
    by_name = {tool.name: tool for tool in tools}
    definitions = [tool.definition() for tool in tools]

    for _ in range(max_turns):
        response = llm.create(system=system, messages=messages, tools=definitions)
        text = text_of(response)
        if text:
            trace.add("message", text, actor=actor)
        if response.stop_reason != "tool_use":
            return text

        # Send the assistant turn back unchanged (it may hold thinking blocks too).
        messages.append({"role": "assistant", "content": response.content})
        results: list[dict[str, Any]] = []
        for block in response.content:
            if getattr(block, "type", None) != "tool_use":
                continue
            trace.add("tool_call", json.dumps(block.input), actor=actor, tool=block.name)
            try:
                if block.name not in by_name:
                    raise LookupError(f"Unknown tool {block.name}")
                output, is_error = by_name[block.name].handler(**block.input), False
            except Exception as exc:  # report tool failures to the agent, do not crash
                output, is_error = f"{type(exc).__name__}: {exc}", True
            trace.add("tool_result", output, actor=actor, tool=block.name, is_error=is_error)
            result = {"type": "tool_result", "tool_use_id": block.id, "content": output}
            if is_error:
                result["is_error"] = True
            results.append(result)
        # All results for one assistant turn go back in a single user message.
        messages.append({"role": "user", "content": results})

    raise TurnLimitReached(f"{actor} used all {max_turns} turns without finishing.")


@dataclass
class Specialist:
    """
    A specialist agent on the team.

    :param name: Agent name the orchestrator delegates to
    :param role: One-line role shown to the orchestrator
    :param system: System prompt for the agent
    :param tools: Tools the agent can call
    """

    name: str
    role: str
    system: str
    tools: list[Tool]


class MultiAgentTeam:
    """
    Multi-agent team where an orchestrator delegates to specialist agents to build a
    population density map. Each specialist (data_engineer, gis_analyst, cartographer,
    reviewer) starts a fresh conversation with its own prompt and tools. Data passes through
    a shared Workspace, not prompts. The reviewer can send the map back to the cartographer
    for revision, and delegations and turns are capped.
    """

    framework = "Multi-agent"

    def __init__(
        self,
        llm: LLM | None = None,
        toolkit: CensusToolkit | None = None,
        log_dir: str | Path | None = "logs",
        echo: bool = True,
        max_delegations: int = 10,
        specialist_turns: int = 6,
    ):
        """
        Initialize the team.

        :param llm: Model client; a default LLM is created when omitted
        :param toolkit: Census data and mapping tools; a default toolkit is created when omitted
        :param log_dir: Directory for the trace log, or None to skip writing it
        :param echo: Whether to print each trace step
        :param max_delegations: Maximum number of delegations by the orchestrator
        :param specialist_turns: Maximum number of model calls per delegation
        """
        self.llm: LLM = llm or LLM()
        self.toolkit: CensusToolkit = toolkit or CensusToolkit()
        self.trace: Trace = Trace("multi_agent", log_dir, echo)
        self.workspace: Workspace = Workspace()
        self.max_delegations: int = max_delegations
        self.specialist_turns: int = specialist_turns
        self.delegations: list[dict[str, str]] = []
        self.specialists: dict[str, Specialist] = {
            specialist.name: specialist for specialist in self._build_specialists()
        }

    def _load_population(self) -> str:
        """
        Load population by state into the workspace.

        :return: A short report of the rows stored
        """
        df = self.toolkit.fetch_population()
        self.workspace.put("population", df)
        return f"Stored 'population': {len(df)} rows from {df.attrs.get('source', 'census')}."

    def _load_boundaries(self) -> str:
        """
        Load state boundary polygons into the workspace.

        :return: A short report of the polygons stored
        """
        gdf = self.toolkit.fetch_boundaries()
        self.workspace.put("boundaries", gdf)
        return f"Stored 'boundaries': {len(gdf)} polygons."

    def _compute_density(self, exclude_states: list[str]) -> str:
        """
        Compute population density and store it in the workspace.

        :param exclude_states: 2-letter codes of states to leave off
        :return: A summary of the density values
        """
        population = self.workspace.get("population", "data_engineer")
        boundaries = self.workspace.get("boundaries", "data_engineer")
        gdf = self.toolkit.compute_density(
            population, boundaries, [state.upper() for state in exclude_states]
        )
        self.workspace.put("density", gdf)
        self.workspace.put("excluded_states", sorted(state.upper() for state in exclude_states))
        return f"Stored 'density' for {len(gdf)} states. Summary: {density_summary(gdf)}"

    def _summarize_density(self) -> str:
        """
        Summarize the stored density data.

        :return: Statistics plus the densest and sparsest states
        """
        gdf = self.workspace.get("density", "gis_analyst")
        ranked = gdf.sort_values("density", ascending=False)
        top = ", ".join(f"{row.STUSPS} {row.density:,.0f}" for row in ranked.head(5).itertuples())
        bottom = ", ".join(
            f"{row.STUSPS} {row.density:,.1f}" for row in ranked.tail(5).itertuples()
        )
        return f"{density_summary(gdf)}\nDensest: {top}\nSparsest: {bottom}"

    def _render_map(self, colormap: str, scheme: str, classes: int, log_scale: bool) -> str:
        """
        Render the choropleth and store its path in the workspace.

        :param colormap: Matplotlib colormap name
        :param scheme: Classification scheme name
        :param classes: Number of classes
        :param log_scale: Whether to classify on a log scale
        :return: The saved map path and style
        """
        gdf = self.workspace.get("density", "gis_analyst")
        style = MapStyle(colormap, scheme, classes, log_scale).validated()
        path = self.toolkit.plot(gdf, "us_population_density_multi_agent.png", style)
        self.workspace.put("map", path)
        self.workspace.put("map_style", style)
        return f"Stored 'map' at {path} with style {style.as_dict()}."

    def _inspect_map(self) -> str:
        """
        Describe the rendered map and its data for the reviewer.

        :return: JSON text with file and style facts
        """
        path = Path(self.workspace.get("map", "cartographer"))
        gdf = self.workspace.get("density", "gis_analyst")
        style = self.workspace.get("map_style", "cartographer")
        return json.dumps(
            {
                "file": str(path),
                "file_exists": path.exists(),
                "file_kb": round(path.stat().st_size / 1024, 1) if path.exists() else 0,
                "excluded_states": self.workspace.artifacts.get("excluded_states", []),
                **describe_map(gdf, style),
            }
        )

    def _build_specialists(self) -> list[Specialist]:
        """
        Build the specialist agents and their tools.

        :return: The data_engineer, gis_analyst, cartographer and reviewer specialists
        """
        footer = " Finish with a short report (under 80 words) of what you did and stored."
        return [
            Specialist(
                "data_engineer",
                "Loads raw population and boundary data into the workspace.",
                "You are the data_engineer on a mapping team. Load the data you are asked for "
                "with your tools. Do not analyse it." + footer,
                [
                    Tool(
                        "load_population",
                        "Load ACS 2022 population by state into 'population'.",
                        EMPTY_SCHEMA,
                        self._load_population,
                    ),
                    Tool(
                        "load_boundaries",
                        "Load US state boundary polygons into 'boundaries'.",
                        EMPTY_SCHEMA,
                        self._load_boundaries,
                    ),
                ],
            ),
            Specialist(
                "gis_analyst",
                "Computes population density from the workspace data and describes it.",
                "You are the gis_analyst on a mapping team. Compute density from the "
                "workspace data, then summarise it. Use 2-letter state codes." + footer,
                [
                    Tool(
                        "compute_density",
                        "Join 'population' to 'boundaries', compute people per sq km of land, "
                        "drop the listed states, store as 'density'.",
                        {
                            "type": "object",
                            "properties": {
                                "exclude_states": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "2-letter codes to leave off, e.g. AK, HI, PR",
                                }
                            },
                            "required": ["exclude_states"],
                            "additionalProperties": False,
                        },
                        self._compute_density,
                    ),
                    Tool(
                        "summarize_density",
                        "Statistics and top/bottom states for 'density'.",
                        EMPTY_SCHEMA,
                        self._summarize_density,
                    ),
                ],
            ),
            Specialist(
                "cartographer",
                "Chooses the map style and renders the choropleth from 'density'.",
                "You are the cartographer on a mapping team. Choose a colormap, a "
                "classification scheme, a class count and whether to use a log scale that "
                "suit the data you are told about, then render the map. If you receive review "
                "feedback, address it in the new render with those four settings; nothing else "
                "about the map can change. " + MAP_FIXED_FEATURES + footer,
                [
                    Tool(
                        "render_map",
                        "Render the choropleth of 'density' and store it as 'map'.",
                        {
                            "type": "object",
                            "properties": {
                                "colormap": {"type": "string", "enum": list(COLORMAPS)},
                                "scheme": {"type": "string", "enum": list(SCHEMES)},
                                "classes": {"type": "integer", "description": "3 to 9"},
                                "log_scale": {"type": "boolean"},
                            },
                            "required": ["colormap", "scheme", "classes", "log_scale"],
                            "additionalProperties": False,
                        },
                        self._render_map,
                    )
                ],
            ),
            Specialist(
                "reviewer",
                "Checks the rendered map against the task. Read-only.",
                "You are the reviewer on a mapping team. Inspect the map and judge whether its "
                "style communicates the density distribution well (a heavily skewed "
                "distribution needs quantiles, natural breaks or a log scale; a sequential "
                "colormap; 5-7 classes). Ask only for changes to the four style settings "
                "(colormap, scheme, classes, log_scale). " + MAP_FIXED_FEATURES + " End your "
                "reply with one line: 'VERDICT: APPROVE' or 'VERDICT: REVISE: <specific change>'.",
                [
                    Tool(
                        "inspect_map",
                        "Facts about the rendered map and its data.",
                        EMPTY_SCHEMA,
                        self._inspect_map,
                    )
                ],
            ),
        ]

    def _delegate(self, agent: str, instruction: str) -> str:
        """
        Run one specialist on one instruction.

        :param agent: Name of the specialist
        :param instruction: Instruction from the orchestrator
        :return: The specialist's report and the workspace listing
        :raises RuntimeError: when the delegation budget is used up
        """
        if len(self.delegations) >= self.max_delegations:
            raise RuntimeError("Delegation budget used up. Summarise and stop.")
        specialist = self.specialists[agent]
        self.delegations.append({"agent": agent, "instruction": instruction})
        self.trace.add("delegate", instruction, actor=f"orchestrator -> {agent}")
        report = run_tool_loop(
            self.llm,
            actor=agent,
            system=specialist.system,
            instruction=f"{instruction}\n\nWorkspace artifacts: {self.workspace.listing()}",
            tools=specialist.tools,
            trace=self.trace,
            max_turns=self.specialist_turns,
        )
        if agent == "reviewer":
            verdict = parse_verdict(report)
            self.workspace.put("verdict", verdict)
        return f"Report from {agent}:\n{report}\n\nWorkspace artifacts: {self.workspace.listing()}"

    def _orchestrator_system(self) -> str:
        """
        Build the orchestrator's system prompt.

        :return: System prompt text
        """
        team = "\n".join(
            f"- {specialist.name}: {specialist.role} "
            f"Tools: {', '.join(tool.name for tool in specialist.tools)}."
            for specialist in self.specialists.values()
        )
        return (
            "You are the orchestrator of a mapping team. You do not touch data yourself; you "
            "delegate. Your team:\n"
            f"{team}\n\n"
            "Rules:\n"
            "- Give each specialist one clear instruction, including anything it needs from "
            "earlier reports (it cannot see them).\n"
            "- Specialists share a workspace of named artifacts. Data never passes through you.\n"
            "- After the map is rendered, have the reviewer check it. If the verdict is REVISE, "
            "pass the feedback to the cartographer and review again (at most two revisions).\n"
            f"- You have at most {self.max_delegations} delegations.\n"
            "- When the reviewer approves, stop calling tools and reply to the user with the "
            "final summary.\n"
            "- A specialist can do only what its tools do. Never ask for work no tool can do.\n\n"
            + MAP_FIXED_FEATURES
        )

    def run(self, task: str = DEFAULT_TASK) -> AgentResult:
        """
        Run the orchestrator until it gives a final summary or runs out of turns.

        :param task: Task given to the orchestrator
        :return: Result with success flag, map path, delegations and trace
        """
        delegate_tool = Tool(
            "delegate",
            "Hand one instruction to one specialist and get its report back.",
            {
                "type": "object",
                "properties": {
                    "agent": {"type": "string", "enum": list(self.specialists)},
                    "instruction": {"type": "string"},
                },
                "required": ["agent", "instruction"],
                "additionalProperties": False,
            },
            self._delegate,
        )
        error = ""
        summary = ""
        try:
            summary = run_tool_loop(
                self.llm,
                actor="orchestrator",
                system=self._orchestrator_system(),
                instruction=task,
                tools=[delegate_tool],
                trace=self.trace,
                max_turns=self.max_delegations + 2,
            )
        except TurnLimitReached as exc:
            error = str(exc)
            self.trace.add("error", error, actor="orchestrator")

        path = self.workspace.artifacts.get("map")
        verdict = self.workspace.artifacts.get("verdict", "none")
        success = path is not None and Path(path).exists()
        return AgentResult(
            framework=self.framework,
            success=success,
            output_path=path,
            steps=[delegation["agent"] for delegation in self.delegations],
            summary=error or summary,
            trace=self.trace,
            extra={"reviewer_verdict": verdict, "delegations": len(self.delegations)},
        )


def parse_verdict(report: str) -> str:
    """
    Read the verdict from the reviewer's report.

    :param report: Reviewer's final text
    :return: "approve", "revise" or "none"
    """
    match = re.search(r"VERDICT:\s*(APPROVE|REVISE)", report, re.IGNORECASE)
    return match.group(1).lower() if match else "none"
