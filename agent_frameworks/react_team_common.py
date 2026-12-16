"""The parts both ReAct-team implementations share.

A ReAct team is a hierarchy of ReAct agents. The supervisor runs the
Thought -> Action -> Observation loop, but its actions are *delegations*: its
Observation is the report a worker sends back. Each worker is itself a ReAct
agent with its own small action set, its own transcript and its own system
prompt. A worker never sees the supervisor's transcript or another worker's.

    supervisor (ReAct)   Action: delegate -> Agent: cartographer -> Instruction: ...
        |                Observation: <cartographer's final answer>
        v
    cartographer (ReAct) Action: create_map ... Observation: Map saved ... Action: finish

``react_team_custom.py`` runs these loops in plain Python;
``react_team_langgraph.py`` runs the same team as a LangGraph state graph. Both
import the workers, prompts, tools and parser from here, so the orchestration
layer is the only difference between them.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .census import (
    MAP_FIXED_FEATURES,
    STYLE_FORMAT,
    CensusToolkit,
    MapStyle,
    density_summary,
    describe_map,
    parse_map_style,
)

DEFAULT_TASK = (
    "Produce a reviewed choropleth map of population density for the contiguous US states, "
    "and a two-sentence description of what it shows."
)

WORKERS: dict[str, dict[str, Any]] = {
    "data_engineer": {
        "role": "loads raw population and boundary data into the shared workspace",
        "actions": {
            "fetch_census_data": "Load ACS 2022 5-year total population for all 50 states, DC "
            "and Puerto Rico (FIPS code, name, population) into 'population'. No filters.",
            "fetch_boundaries": "Load the Census 1:20M state boundary polygons (FIPS code, "
            "postal code, name, land area ALAND) into 'boundaries'. No filters.",
        },
    },
    "gis_analyst": {
        "role": "computes population density for the contiguous states and describes it",
        "actions": {
            "compute_density": "Join 'population' to 'boundaries' on FIPS code, divide by "
            "land area (ALAND) to get people per sq km, keep the 48 contiguous states plus "
            "DC (AK, HI, PR left off), store as 'density'. Takes no options.",
            "summarize_density": "Report statistics and the densest and sparsest states.",
        },
    },
    "cartographer": {
        "role": "chooses the map style and renders the choropleth",
        "actions": {
            "create_map": "Render 'density' as a choropleth and store it as 'map', replacing "
            "any earlier render. The only settings are colormap, scheme, classes and "
            "log_scale; put them on lines after the Action line.",
        },
    },
    "reviewer": {
        "role": "inspects the rendered map and approves it or asks for a revision",
        "actions": {
            "inspect_map": "Facts about the rendered map: title, legend, projection, source "
            "note, style, class value ranges, states per class and a data summary.",
        },
    },
}
FINISH = "finish"

# --------------------------------------------------------------------------- prompts

SUPERVISOR_SYSTEM = (
    "You are the supervisor of a mapping team, working as a ReAct agent. You never touch data; "
    "each of your actions delegates one instruction to one teammate, and the Observation you "
    "get back is that teammate's report. Teammates cannot see each other's reports, so put "
    "everything a teammate needs into its instruction. After the map exists, have the reviewer "
    "check it; if the verdict is REVISE, send the feedback to the cartographer and review again "
    "(at most two revisions). Finish when the reviewer approves.\n\n"
    "A teammate can do only its listed actions, and none of them take options beyond those "
    "described. Never ask for work no action can do, such as other units, other filters, "
    "other file names or extra checks. " + MAP_FIXED_FEATURES
)

SUPERVISOR_PROMPT = """Task: {task}

Your team:
{team}

Transcript so far:
{transcript}

Reply in exactly one of these two formats.
To delegate:
Thought: <one or two sentences>
Action: delegate
Agent: <teammate name>
Instruction: <one instruction on one line>

To finish:
Thought: <one or two sentences>
Action: finish
Answer: <final summary for the user>"""

WORKER_SYSTEM = (
    "You are the {name}, a ReAct agent on a mapping team. Your job: {role}. Work only on the "
    "instruction you are given. Alternate one short Thought with one Action, then read the "
    "Observation. Never invent an Observation. When the instruction is done, use the finish "
    "action and put your report in the Answer line."
)

WORKER_PROMPT = """Instruction: {instruction}

Your actions:
{actions}
- finish: Stop and report. Follow it with a line 'Answer: <report under 80 words>'.

Workspace artifacts: {workspace}

Transcript so far:
{transcript}

Reply in this format:
Thought: <one or two sentences>
Action: <one action name>
{extra}"""

REVIEWER_EXTRA = (
    "Judge only the four settings the cartographer controls: does the style show the "
    "distribution well (a skewed distribution needs quantiles, natural breaks or a log scale; "
    "a sequential colormap; 5-7 classes; no class nearly empty)? " + MAP_FIXED_FEATURES + " "
    "Do not ask for anything outside the four settings. When you finish, end the Answer with "
    "'VERDICT: APPROVE' or 'VERDICT: REVISE: <new colormap, scheme, classes or log_scale>'."
)


def team_listing() -> str:
    """Each teammate with its exact actions, so the supervisor asks only for possible work."""
    lines = []
    for name, spec in WORKERS.items():
        lines.append(f"- {name}: {spec['role']}. Actions:")
        lines += [f"    - {action}: {desc}" for action, desc in spec["actions"].items()]
    return "\n".join(lines)


def worker_system(name: str) -> str:
    return WORKER_SYSTEM.format(name=name, role=WORKERS[name]["role"])


def worker_prompt(name: str, instruction: str, workspace: str, transcript: list[str]) -> str:
    actions = "\n".join(f"- {a}: {d}" for a, d in WORKERS[name]["actions"].items())
    extra = ""
    if name == "cartographer":
        extra = (
            f"If the action is create_map, add these lines after the Action line:\n{STYLE_FORMAT}"
        )
    elif name == "reviewer":
        extra = REVIEWER_EXTRA
    return WORKER_PROMPT.format(
        instruction=instruction,
        actions=actions,
        workspace=workspace,
        transcript="\n".join(transcript) or "(nothing yet)",
        extra=extra,
    )


def supervisor_prompt(task: str, transcript: list[str]) -> str:
    return SUPERVISOR_PROMPT.format(
        task=task, team=team_listing(), transcript="\n".join(transcript) or "(nothing yet)"
    )


# --------------------------------------------------------------------------- parsing


@dataclass
class ReActReply:
    thought: str = ""
    action: str = ""
    agent: str = ""
    instruction: str = ""
    answer: str = ""


def parse_reply(text: str) -> ReActReply:
    """Read Thought / Action / Agent / Instruction / Answer fields from a reply.

    ``Answer`` runs to the end of the reply, so multi-line reports survive.
    Markdown emphasis and backticks are ignored.
    """
    reply = ReActReply()
    lines = [raw.replace("*", "").replace("`", "").strip() for raw in text.splitlines()]
    for index, line in enumerate(lines):
        match = re.match(
            r"(thought|reasoning|action|agent|instruction|answer)\s*:\s*(.*)", line, re.IGNORECASE
        )
        if not match:
            continue
        key, value = match.group(1).lower(), match.group(2).strip()
        if key == "answer":
            reply.answer = "\n".join([value, *lines[index + 1 :]]).strip()
            break
        if key in ("thought", "reasoning") and not reply.thought:
            reply.thought = value
        elif key == "action" and not reply.action:
            reply.action = (value.split() or [""])[0].lower()
        elif key == "agent" and not reply.agent:
            reply.agent = (value.split() or [""])[0].lower()
        elif key == "instruction" and not reply.instruction:
            reply.instruction = value
    return reply


def parse_verdict(report: str) -> str:
    """``approve``, ``revise`` or ``none`` from a reviewer report."""
    match = re.search(r"VERDICT:\s*(APPROVE|REVISE)", report, re.IGNORECASE)
    return match.group(1).lower() if match else "none"


# --------------------------------------------------------------------------- tools


@dataclass
class TeamTools:
    """Runs worker actions against a shared workspace of named artifacts."""

    toolkit: CensusToolkit
    map_filename: str
    artifacts: dict[str, Any] = field(default_factory=dict)

    def listing(self) -> str:
        return ", ".join(sorted(self.artifacts)) or "(empty)"

    def _need(self, name: str, owner: str) -> Any:
        if name not in self.artifacts:
            raise LookupError(f"'{name}' is not in the workspace yet; the {owner} produces it.")
        return self.artifacts[name]

    def execute(self, agent: str, action: str, reply: str) -> str:
        """Run one action for one worker and return the Observation text. Never raises."""
        if action not in WORKERS[agent]["actions"]:
            allowed = ", ".join([*WORKERS[agent]["actions"], FINISH])
            return f"Error: '{action}' is not one of your actions ({allowed})."
        try:
            return self._run(action, reply)
        except Exception as exc:  # the agent should see the failure and adapt
            return f"Error: {type(exc).__name__}: {exc}"

    def _run(self, action: str, reply: str) -> str:
        if action == "fetch_census_data":
            df = self.toolkit.fetch_population()
            self.artifacts["population"] = df
            return (
                f"Stored 'population': {len(df)} rows (50 states, DC, PR) with columns "
                f"{', '.join(df.columns)}; source: {df.attrs.get('source', 'census')}."
            )
        if action == "fetch_boundaries":
            gdf = self.toolkit.fetch_boundaries()
            self.artifacts["boundaries"] = gdf
            has_aland = "ALAND" in gdf.columns
            return (
                f"Stored 'boundaries': {len(gdf)} polygons, CRS {gdf.crs}, land area field "
                f"ALAND {'present' if has_aland else 'missing'}."
            )
        if action == "compute_density":
            gdf = self.toolkit.compute_density(
                self._need("population", "data_engineer"), self._need("boundaries", "data_engineer")
            )
            self.artifacts["density"] = gdf
            return (
                f"Stored 'density' for {len(gdf)} units (contiguous states plus DC; AK, HI, PR "
                f"left off), people per sq km of land area. {density_summary(gdf)}"
            )
        if action == "summarize_density":
            gdf = self._need("density", "gis_analyst")
            ranked = gdf.sort_values("density", ascending=False)
            top = ", ".join(f"{r.STUSPS} {r.density:,.0f}" for r in ranked.head(5).itertuples())
            low = ", ".join(f"{r.STUSPS} {r.density:,.1f}" for r in ranked.tail(5).itertuples())
            return f"{density_summary(gdf)}\nDensest: {top}\nSparsest: {low}"
        if action == "create_map":
            style = parse_map_style(reply, MapStyle())
            path = self.toolkit.plot(self._need("density", "gis_analyst"), self.map_filename, style)
            self.artifacts["map"] = path
            self.artifacts["map_style"] = style
            return f"Stored 'map' at {path} with style {style.as_dict()}."
        if action == "inspect_map":
            path = Path(self._need("map", "cartographer"))
            gdf = self._need("density", "gis_analyst")
            facts = describe_map(gdf, self.artifacts["map_style"])
            return json.dumps({"file_exists": path.exists(), **facts})
        raise ValueError(f"Unhandled action {action}")
