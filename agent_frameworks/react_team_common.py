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
    """
    List each teammate with its exact actions, so the supervisor asks only for possible work.

    :return: The team listing, one line per teammate and per action
    """
    lines: list[str] = []
    for name, spec in WORKERS.items():
        lines.append(f"- {name}: {spec['role']}. Actions:")
        lines += [
            f"    - {action}: {description}" for action, description in spec["actions"].items()
        ]
    return "\n".join(lines)


def worker_system(name: str) -> str:
    """
    Build the system prompt for one worker.

    :param name: Worker name, a key of WORKERS
    :return: The worker's system prompt
    """
    return WORKER_SYSTEM.format(name=name, role=WORKERS[name]["role"])


def worker_prompt(name: str, instruction: str, workspace: str, transcript: list[str]) -> str:
    """
    Build the user prompt for one step of a worker's ReAct loop.

    :param name: Worker name, a key of WORKERS
    :param instruction: Instruction the supervisor delegated to the worker
    :param workspace: Names of the artifacts in the shared workspace
    :param transcript: The worker's Thought, Action and Observation lines so far
    :return: The worker prompt
    """
    actions = "\n".join(
        f"- {action}: {description}" for action, description in WORKERS[name]["actions"].items()
    )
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
    """
    Build the user prompt for one turn of the supervisor's ReAct loop.

    :param task: The overall task for the team
    :param transcript: The supervisor's Thought, Action and Observation lines so far
    :return: The supervisor prompt
    """
    return SUPERVISOR_PROMPT.format(
        task=task, team=team_listing(), transcript="\n".join(transcript) or "(nothing yet)"
    )


@dataclass
class ReActReply:
    """
    The fields parsed from one ReAct reply.

    :param thought: Text of the Thought line
    :param action: First word of the Action line, lower case
    :param agent: First word of the Agent line, lower case
    :param instruction: Text of the Instruction line
    :param answer: Text from the Answer line to the end of the reply
    """

    thought: str = ""
    action: str = ""
    agent: str = ""
    instruction: str = ""
    answer: str = ""


def parse_reply(text: str) -> ReActReply:
    """
    Read the Thought, Action, Agent, Instruction and Answer fields from a reply.

    The Answer runs to the end of the reply, so multi-line reports survive.
    Markdown emphasis and backticks are ignored.

    :param text: Raw model reply
    :return: The parsed reply
    """
    reply = ReActReply()
    lines = [raw_line.replace("*", "").replace("`", "").strip() for raw_line in text.splitlines()]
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
    """
    Read the verdict from a reviewer report.

    :param report: The reviewer's final report
    :return: "approve", "revise" or "none"
    """
    match = re.search(r"VERDICT:\s*(APPROVE|REVISE)", report, re.IGNORECASE)
    return match.group(1).lower() if match else "none"


@dataclass
class TeamTools:
    """
    Runs worker actions against a shared workspace of named artifacts.

    A ReAct team is a supervisor whose actions delegate to workers. Each worker is
    a ReAct agent with its own actions, transcript and system prompt. The custom and
    LangGraph teams share these tools, prompts and parser, so only orchestration differs.

    :param toolkit: Census toolkit that fetches data and renders maps
    :param map_filename: File name for the rendered map
    :param artifacts: Shared workspace of named artifacts
    """

    toolkit: CensusToolkit
    map_filename: str
    artifacts: dict[str, Any] = field(default_factory=dict)

    def listing(self) -> str:
        """
        List the artifact names in the workspace.

        :return: Comma-separated artifact names, or "(empty)"
        """
        return ", ".join(sorted(self.artifacts)) or "(empty)"

    def _need(self, name: str, owner: str) -> Any:
        """
        Get an artifact that an earlier action must have produced.

        :param name: Artifact name
        :param owner: Worker that produces the artifact, named in the error
        :return: The artifact
        :raises LookupError: when the artifact is not in the workspace
        """
        if name not in self.artifacts:
            raise LookupError(f"'{name}' is not in the workspace yet; the {owner} produces it.")
        return self.artifacts[name]

    def execute(self, agent: str, action: str, reply: str) -> str:
        """
        Run one action for one worker. Errors come back as Observation text, never raised.

        :param agent: Worker name
        :param action: Action name from the worker's reply
        :param reply: Raw worker reply, which holds the map style lines
        :return: The Observation text
        """
        if action not in WORKERS[agent]["actions"]:
            allowed = ", ".join([*WORKERS[agent]["actions"], FINISH])
            return f"Error: '{action}' is not one of your actions ({allowed})."
        try:
            return self._run(action, reply)
        except Exception as exc:  # The agent sees the error and can adapt.
            return f"Error: {type(exc).__name__}: {exc}"

    def _run(self, action: str, reply: str) -> str:
        """
        Dispatch one action to the toolkit and store its result in the workspace.

        :param action: Action name
        :param reply: Raw worker reply, which holds the map style lines
        :return: The Observation text
        :raises ValueError: when the action has no handler
        """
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
            densest = ", ".join(
                f"{row.STUSPS} {row.density:,.0f}" for row in ranked.head(5).itertuples()
            )
            sparsest = ", ".join(
                f"{row.STUSPS} {row.density:,.1f}" for row in ranked.tail(5).itertuples()
            )
            return f"{density_summary(gdf)}\nDensest: {densest}\nSparsest: {sparsest}"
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
