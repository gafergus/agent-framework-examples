from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .census import STYLE_FORMAT, CensusToolkit, MapStyle, density_summary, parse_map_style
from .llm import LLM
from .trace import AgentResult, Trace

DEFAULT_TASK = "Create a choropleth map of population density for the contiguous US states."

ACTIONS = {
    "fetch_census_data": "Load total population by state (ACS 2022 5-year).",
    "fetch_boundaries": "Download US state boundary polygons.",
    "compute_density": "Join population to boundaries and compute people per sq km.",
    "create_map": (
        "Render the choropleth. Put style lines after the Action line: colormap, scheme, "
        "classes and log_scale."
    ),
    "finish": "Stop. Use only after create_map has succeeded.",
}

SYSTEM = (
    "You are a ReAct agent. You solve a task by alternating a short Thought with exactly one "
    "Action. After each action you will see an Observation. Base the next Thought on the "
    "Observations so far. Never invent an Observation."
)

PROMPT = """Task: {task}

Available actions:
{actions}

Transcript so far:
{transcript}

Reply in exactly this format:
Thought: <one or two sentences>
Action: <one action name>
If the action is create_map, add these lines after the Action line:
{style_format}"""


def parse_step(text: str) -> tuple[str, str]:
    """
    Pull the Thought and Action out of one model reply.

    Markdown emphasis, backticks and "Reasoning:" in place of "Thought:" are tolerated.

    :param text: Raw model reply
    :return: A (thought, action) tuple, with an empty string for any missing field
    """
    thought, action = "", ""
    for raw_line in text.splitlines():
        line = raw_line.replace("*", "").replace("`", "").strip()
        match = re.match(r"(thought|reasoning)\s*:\s*(.*)", line, re.IGNORECASE)
        if match and not thought:
            thought = match.group(2).strip()
            continue
        match = re.match(r"action\s*:\s*([A-Za-z_]+)", line, re.IGNORECASE)
        if match and not action:
            action = match.group(1).strip().lower()
    return thought, action


class ReActAgent:
    """
    ReAct agent that alternates Thought, Action and Observation to build a population
    density map. The model sees the whole transcript so far and picks each next action
    itself. Errors come back as observations, so the agent can notice a mistake and recover.
    Based on Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models" (2022).
    """

    framework = "ReAct"

    def __init__(
        self,
        llm: LLM | None = None,
        toolkit: CensusToolkit | None = None,
        max_steps: int = 10,
        log_dir: str | Path | None = "logs",
        echo: bool = True,
    ):
        """
        Initialize the ReAct agent.

        :param llm: Model client; a default LLM is created when omitted
        :param toolkit: Census data and mapping tools; a default toolkit is created when omitted
        :param max_steps: Maximum number of Thought/Action cycles
        :param log_dir: Directory for the trace log, or None to skip writing it
        :param echo: Whether to print each trace step
        """
        self.llm: LLM = llm or LLM()
        self.toolkit: CensusToolkit = toolkit or CensusToolkit()
        self.max_steps: int = max_steps
        self.trace: Trace = Trace("react", log_dir, echo)
        self.state: dict[str, Any] = {"population": None, "boundaries": None, "density": None}
        self.output_path: Path | None = None

    def _act(self, action: str, reply: str) -> str:
        """
        Run one action and describe what happened.

        :param action: Name of the action to run
        :param reply: Full model reply, read for map style lines
        :return: Observation text for the transcript
        """
        if action == "fetch_census_data":
            df = self.toolkit.fetch_population()
            self.state["population"] = df
            source = df.attrs.get("source", "census")
            return f"Loaded population for {len(df)} states and territories from {source}."
        if action == "fetch_boundaries":
            gdf = self.toolkit.fetch_boundaries()
            self.state["boundaries"] = gdf
            return f"Loaded {len(gdf)} boundary polygons."
        if action == "compute_density":
            if self.state["population"] is None or self.state["boundaries"] is None:
                missing = [
                    name for name in ("population", "boundaries") if self.state[name] is None
                ]
                return f"Error: cannot compute density yet; missing {', '.join(missing)}."
            gdf = self.toolkit.compute_density(self.state["population"], self.state["boundaries"])
            self.state["density"] = gdf
            return f"Computed density. Summary: {density_summary(gdf)}"
        if action == "create_map":
            if self.state["density"] is None:
                return "Error: no density data yet; run compute_density first."
            style = parse_map_style(reply, MapStyle())
            self.output_path = self.toolkit.plot(
                self.state["density"], "us_population_density_react.png", style
            )
            return f"Map saved to {self.output_path} with style {style.as_dict()}."
        return f"Error: unknown action '{action}'. Choose one of: {', '.join(ACTIONS)}."

    def run(self, task: str = DEFAULT_TASK) -> AgentResult:
        """
        Run the Thought/Action/Observation loop until the map is made or steps run out.

        :param task: Task description given to the model
        :return: Result with success flag, output path, actions taken and trace
        """
        transcript: list[str] = []
        actions_taken: list[str] = []
        action_list = "\n".join(f"- {name}: {desc}" for name, desc in ACTIONS.items())

        for _ in range(self.max_steps):
            prompt = PROMPT.format(
                task=task,
                actions=action_list,
                transcript="\n".join(transcript) or "(nothing yet)",
                style_format=STYLE_FORMAT,
            )
            reply = self.llm.ask(SYSTEM, prompt, max_tokens=2000)
            thought, action = parse_step(reply)
            self.trace.add("thought", thought or reply)
            transcript.append(f"Thought: {thought}")
            transcript.append(f"Action: {action or '(none)'}")

            if action == "finish":
                actions_taken.append(action)
                if self.output_path is not None:
                    break
                observation = "Error: the map has not been created yet."
            else:
                actions_taken.append(action or "(none)")
                try:
                    observation = self._act(action, reply)
                except Exception as exc:  # report tool failures to the agent as observations
                    observation = f"Error: {type(exc).__name__}: {exc}"
            self.trace.add("observation", observation, action=action)
            transcript.append(f"Observation: {observation}")

        success = self.output_path is not None and self.output_path.exists()
        return AgentResult(
            framework=self.framework,
            success=success,
            output_path=self.output_path,
            steps=actions_taken,
            summary="Map created." if success else "Stopped before a map was created.",
            trace=self.trace,
        )
