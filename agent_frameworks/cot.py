from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .census import STYLE_FORMAT, CensusToolkit, MapStyle, density_summary, parse_map_style
from .llm import LLM
from .trace import AgentResult, Trace

DEFAULT_TASK = (
    "Create a choropleth map of population density for the contiguous US states, using an "
    "appropriate colour scheme and classification method."
)

OPERATIONS = {
    "fetch_census_data": "load population by state",
    "fetch_boundaries": "load state boundary polygons",
    "compute_density": "join the two and compute people per sq km",
    "create_map": "choose a style and render the choropleth",
    "analyze": "reasoning only, no code runs",
}
# Executable operations, in the only order that works.
REQUIRED_ORDER = ["fetch_census_data", "fetch_boundaries", "compute_density", "create_map"]

# Prompts ask for an "analysis"; "state your reasoning" can trip a reasoning_extraction refusal.
SYSTEM = (
    "You are a careful data scientist. Before each step of a data pipeline runs, you write a "
    "short technical analysis of that step: its preconditions, its risks and how to check "
    "its result."
)

PLAN_PROMPT = """Task: {task}

Break the task into 4-6 steps. Each step uses exactly one operation:
{operations}

Write each step as:
Step <n> [<operation>]: <title>
Purpose: <why this step is needed and what it must produce>"""

STEP_PROMPT = """Overall task: {task}
Current step: {title} (operation: {operation})
Purpose from the plan: {planned}
What is known so far:
{known}

Write a short analysis of this step (under 250 words): what must be true before it runs, what
could go wrong, and how to check that it worked. {extra}"""


@dataclass
class PlanStep:
    """
    One step of the chain-of-thought plan.

    :param operation: Operation name from OPERATIONS
    :param title: Short title of the step
    :param reasoning: Purpose of the step, as written in the plan
    """

    operation: str
    title: str
    reasoning: str = ""


def parse_plan(text: str) -> list[PlanStep]:
    """
    Read "Step n [operation]: title" blocks from the planner's reply.

    :param text: Raw planner reply
    :return: Plan steps with known operations, in order
    """
    steps: list[PlanStep] = []
    header = re.compile(r"step\s*\d+\s*\[\s*([a-z_]+)\s*\]\s*:?\s*(.*)", re.IGNORECASE)
    for raw_line in text.splitlines():
        line = raw_line.replace("*", "").replace("#", "").replace("`", "").strip()
        match = header.match(line)
        if match:
            operation = match.group(1).lower()
            if operation in OPERATIONS:
                steps.append(PlanStep(operation, match.group(2).strip() or operation))
            continue
        if steps and line.lower().startswith(("purpose:", "reasoning:")):
            steps[-1].reasoning = line.split(":", 1)[1].strip()
    return steps


def plan_is_executable(steps: list[PlanStep]) -> bool:
    """
    Check that the plan runs every required operation once, in a workable order.

    :param steps: Parsed plan steps
    :return: True when the executable steps match REQUIRED_ORDER
    """
    executable = [step.operation for step in steps if step.operation != "analyze"]
    return executable == REQUIRED_ORDER


def canonical_plan() -> list[PlanStep]:
    """
    Build the fallback plan that runs each required operation in order.

    :return: Plan steps for REQUIRED_ORDER
    """
    return [PlanStep(operation, OPERATIONS[operation]) for operation in REQUIRED_ORDER]


class ChainOfThoughtAgent:
    """
    Chain-of-Thought agent that plans every step up front to build a population density map.
    For each step the model writes an analysis, then the agent runs the step. It does not
    re-plan from results: the chain is linear and stops at the first error. The analysis of
    the map step sets the map style.
    Based on Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in LLMs" (2022).
    """

    framework = "Chain-of-Thought"

    def __init__(
        self,
        llm: LLM | None = None,
        toolkit: CensusToolkit | None = None,
        log_dir: str | Path | None = "logs",
        echo: bool = True,
    ):
        """
        Initialize the Chain-of-Thought agent.

        :param llm: Model client; a default LLM is created when omitted
        :param toolkit: Census data and mapping tools; a default toolkit is created when omitted
        :param log_dir: Directory for the trace log, or None to skip writing it
        :param echo: Whether to print each trace step
        """
        self.llm: LLM = llm or LLM()
        self.toolkit: CensusToolkit = toolkit or CensusToolkit()
        self.trace: Trace = Trace("cot", log_dir, echo)
        self.data: dict[str, Any] = {"population": None, "boundaries": None, "density": None}
        self.output_path: Path | None = None
        self.style: MapStyle | None = None

    def plan(self, task: str) -> list[PlanStep]:
        """
        Ask the model for a plan, falling back to the canonical plan if it cannot run.

        :param task: Task description given to the model
        :return: Plan steps to execute
        """
        operations = "\n".join(f"- {name}: {desc}" for name, desc in OPERATIONS.items())
        reply = self.llm.ask(SYSTEM, PLAN_PROMPT.format(task=task, operations=operations), 3000)
        self.trace.add("plan", reply)
        steps = parse_plan(reply)
        if not plan_is_executable(steps):
            self.trace.add(
                "plan_rejected",
                "The plan does not run fetch -> boundaries -> density -> map exactly once, in "
                "order. Using the canonical plan instead.",
            )
            steps = canonical_plan()
        return steps

    def _known(self) -> str:
        """
        Describe the data loaded so far.

        :return: One line per loaded dataset, or a placeholder when nothing is loaded
        """
        lines: list[str] = []
        if self.data["population"] is not None:
            lines.append(f"- population rows: {len(self.data['population'])}")
        if self.data["boundaries"] is not None:
            lines.append(f"- boundary polygons: {len(self.data['boundaries'])}")
        if self.data["density"] is not None:
            lines.append(f"- density summary: {density_summary(self.data['density'])}")
        return "\n".join(lines) or "- nothing yet"

    def reason(self, task: str, step: PlanStep) -> str:
        """
        Ask the model for an analysis of one step and log it.

        :param task: Task description given to the model
        :param step: Plan step to analyse
        :return: The model's analysis text
        """
        extra = ""
        if step.operation == "create_map":
            extra = f"End your answer with exactly these four lines:\n{STYLE_FORMAT}"
        prompt = STEP_PROMPT.format(
            task=task,
            title=step.title,
            operation=step.operation,
            planned=step.reasoning or "(none)",
            known=self._known(),
            extra=extra,
        )
        reasoning = self.llm.ask(SYSTEM, prompt, 3000)
        self.trace.add("reasoning", reasoning, actor=step.operation)
        return reasoning

    def execute(self, step: PlanStep, reasoning: str) -> str:
        """
        Run one plan step.

        :param step: Plan step to run
        :param reasoning: Analysis text for the step, read for map style lines
        :return: A short description of the result
        :raises ValueError: when the step has an unknown operation
        """
        operation = step.operation
        if operation == "analyze":
            return "Reasoning step; nothing to execute."
        if operation == "fetch_census_data":
            self.data["population"] = self.toolkit.fetch_population()
            return f"Loaded {len(self.data['population'])} population rows."
        if operation == "fetch_boundaries":
            self.data["boundaries"] = self.toolkit.fetch_boundaries()
            return f"Loaded {len(self.data['boundaries'])} boundary polygons."
        if operation == "compute_density":
            self.data["density"] = self.toolkit.compute_density(
                self.data["population"], self.data["boundaries"]
            )
            return f"Density summary: {density_summary(self.data['density'])}"
        if operation == "create_map":
            self.style = parse_map_style(reasoning, MapStyle())
            self.output_path = self.toolkit.plot(
                self.data["density"], "us_population_density_cot.png", self.style
            )
            return f"Map saved to {self.output_path} with style {self.style.as_dict()}."
        raise ValueError(f"Unknown operation {operation}")

    def reflect(self, task: str) -> str:
        """
        Ask the model whether the chain met the task and log its answer.

        :param task: Task description given to the model
        :return: The model's reflection text
        """
        reflection = self.llm.ask(
            SYSTEM,
            f"Task: {task}\nResult:\n{self._known()}\n- map style: "
            f"{self.style.as_dict() if self.style else None}\n\n"
            "In under 150 words: did the chain of steps meet the task, and what is the main "
            "pattern the map shows?",
            2000,
        )
        self.trace.add("reflection", reflection)
        return reflection

    def run(self, task: str = DEFAULT_TASK) -> AgentResult:
        """
        Plan, then analyse and run each step in order, stopping at the first error.

        :param task: Task description
        :return: Result with success flag, output path, steps run and trace
        """
        steps = self.plan(task)
        executed: list[str] = []
        error = ""
        for step in steps:
            reasoning = self.reason(task, step)
            try:
                outcome = self.execute(step, reasoning)
            except Exception as exc:  # the chain is linear, so stop at the first error
                error = f"{step.operation} failed: {type(exc).__name__}: {exc}"
                self.trace.add("error", error, actor=step.operation)
                break
            executed.append(step.operation)
            self.trace.add("execution", outcome, actor=step.operation)

        success = self.output_path is not None and self.output_path.exists()
        reflection = self.reflect(task) if success else ""
        return AgentResult(
            framework=self.framework,
            success=success,
            output_path=self.output_path,
            steps=executed,
            summary=error or reflection,
            trace=self.trace,
            extra={"plan": [step.operation for step in steps]},
        )
