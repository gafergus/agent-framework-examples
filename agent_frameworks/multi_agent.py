"""Multi-agent orchestration: a lead agent delegates to specialist agents.

The other three frameworks are each *one* agent using a reasoning pattern. Here
there are five agents, each a separate model conversation with its own system
prompt, its own tools and its own context window:

    orchestrator ── delegate ──> data_engineer   (fetches population + boundaries)
                 ── delegate ──> gis_analyst     (computes and summarises density)
                 ── delegate ──> cartographer    (chooses a style, renders the map)
                 ── delegate ──> reviewer        (inspects the map, approves or asks for a revision)

How the parts fit:

* **Delegation as a tool.** The orchestrator's only tool is ``delegate(agent,
  instruction)``. It decides who works next, in what order, and when the job is
  done. It never touches data itself.
* **Context isolation.** Each delegation starts the specialist on a fresh
  conversation that holds only its instruction. Specialists do not see each
  other's transcripts, which keeps each context small and each role focused.
* **Shared workspace, not shared prompts.** Data frames never pass through a
  prompt. Agents store and read named artifacts (``population``, ``density``,
  ``map``) in a ``Workspace``; reports between agents are short text.
* **Review loop.** The reviewer is a separate agent with read-only tools. If it
  answers ``VERDICT: REVISE``, the orchestrator sends the feedback back to the
  cartographer. This is a generator-critic pair, which one agent cannot provide.
* **Budgets.** Delegations and per-agent turns are capped, so a confused team
  stops instead of looping.

All agents use native tool use (the Messages API ``tools`` parameter) with a
hand-written loop, so every step of the orchestration is visible in this file.
"""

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


# --------------------------------------------------------------------------- plumbing


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[..., str]

    def definition(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
            "strict": True,
        }


@dataclass
class Workspace:
    """Named artifacts the agents share instead of passing data through prompts."""

    artifacts: dict[str, Any] = field(default_factory=dict)

    def put(self, name: str, value: Any) -> None:
        self.artifacts[name] = value

    def get(self, name: str, owner: str) -> Any:
        if name not in self.artifacts:
            raise LookupError(f"'{name}' is not in the workspace yet; the {owner} produces it.")
        return self.artifacts[name]

    def listing(self) -> str:
        return ", ".join(sorted(self.artifacts)) or "(empty)"


class TurnLimitReached(RuntimeError):
    pass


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
    """Run one agent until it answers without calling a tool. Returns its final text."""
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
        results = []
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


# --------------------------------------------------------------------------- the team


@dataclass
class Specialist:
    name: str
    role: str
    system: str
    tools: list[Tool]


class MultiAgentTeam:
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
        self.llm = llm or LLM()
        self.toolkit = toolkit or CensusToolkit()
        self.trace = Trace("multi_agent", log_dir, echo)
        self.workspace = Workspace()
        self.max_delegations = max_delegations
        self.specialist_turns = specialist_turns
        self.delegations: list[dict[str, str]] = []
        self.specialists = {s.name: s for s in self._build_specialists()}

    # ------------------------------------------------------------ specialist tools

    def _load_population(self) -> str:
        df = self.toolkit.fetch_population()
        self.workspace.put("population", df)
        return f"Stored 'population': {len(df)} rows from {df.attrs.get('source', 'census')}."

    def _load_boundaries(self) -> str:
        gdf = self.toolkit.fetch_boundaries()
        self.workspace.put("boundaries", gdf)
        return f"Stored 'boundaries': {len(gdf)} polygons."

    def _compute_density(self, exclude_states: list[str]) -> str:
        population = self.workspace.get("population", "data_engineer")
        boundaries = self.workspace.get("boundaries", "data_engineer")
        gdf = self.toolkit.compute_density(
            population, boundaries, [s.upper() for s in exclude_states]
        )
        self.workspace.put("density", gdf)
        self.workspace.put("excluded_states", sorted(s.upper() for s in exclude_states))
        return f"Stored 'density' for {len(gdf)} states. Summary: {density_summary(gdf)}"

    def _summarize_density(self) -> str:
        gdf = self.workspace.get("density", "gis_analyst")
        ranked = gdf.sort_values("density", ascending=False)
        top = ", ".join(f"{r.STUSPS} {r.density:,.0f}" for r in ranked.head(5).itertuples())
        bottom = ", ".join(f"{r.STUSPS} {r.density:,.1f}" for r in ranked.tail(5).itertuples())
        return f"{density_summary(gdf)}\nDensest: {top}\nSparsest: {bottom}"

    def _render_map(self, colormap: str, scheme: str, classes: int, log_scale: bool) -> str:
        gdf = self.workspace.get("density", "gis_analyst")
        style = MapStyle(colormap, scheme, classes, log_scale).validated()
        path = self.toolkit.plot(gdf, "us_population_density_multi_agent.png", style)
        self.workspace.put("map", path)
        self.workspace.put("map_style", style)
        return f"Stored 'map' at {path} with style {style.as_dict()}."

    def _inspect_map(self) -> str:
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

    # ------------------------------------------------------------ orchestration

    def _delegate(self, agent: str, instruction: str) -> str:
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
        team = "\n".join(
            f"- {s.name}: {s.role} Tools: {', '.join(t.name for t in s.tools)}."
            for s in self.specialists.values()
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
            steps=[d["agent"] for d in self.delegations],
            summary=error or summary,
            trace=self.trace,
            extra={"reviewer_verdict": verdict, "delegations": len(self.delegations)},
        )


def parse_verdict(report: str) -> str:
    """``approve``, ``revise`` or ``none`` from the reviewer's final line."""
    match = re.search(r"VERDICT:\s*(APPROVE|REVISE)", report, re.IGNORECASE)
    return match.group(1).lower() if match else "none"
