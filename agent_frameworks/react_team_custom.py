"""Multi-agent ReAct team, hand-written: no orchestration framework.

The whole orchestration is two nested loops. The outer loop is the supervisor's
ReAct loop; running one of its actions means running a worker's ReAct loop to
completion and using the worker's final answer as the supervisor's Observation.
Compare with ``react_team_langgraph.py``, which runs the same team (same prompts,
workers and tools) as a LangGraph state graph.
"""

from __future__ import annotations

from pathlib import Path

from .census import CensusToolkit
from .llm import LLM
from .react_team_common import (
    DEFAULT_TASK,
    FINISH,
    SUPERVISOR_SYSTEM,
    WORKERS,
    TeamTools,
    parse_reply,
    parse_verdict,
    supervisor_prompt,
    worker_prompt,
    worker_system,
)
from .trace import AgentResult, Trace


class ReActTeam:
    framework = "ReAct team (custom)"
    map_filename = "us_population_density_react_team.png"

    def __init__(
        self,
        llm: LLM | None = None,
        toolkit: CensusToolkit | None = None,
        log_dir: str | Path | None = "logs",
        echo: bool = True,
        max_delegations: int = 10,
        worker_steps: int = 6,
    ):
        self.llm = llm or LLM()
        self.tools = TeamTools(toolkit or CensusToolkit(), self.map_filename)
        self.trace = Trace("react_team_custom", log_dir, echo)
        self.max_delegations = max_delegations
        self.worker_steps = worker_steps
        self.delegations: list[str] = []
        self.verdict = "none"

    def run_worker(self, agent: str, instruction: str) -> str:
        """Run one worker's ReAct loop and return its final report."""
        transcript: list[str] = []
        observation = ""
        for _ in range(self.worker_steps):
            prompt = worker_prompt(agent, instruction, self.tools.listing(), transcript)
            raw = self.llm.ask(worker_system(agent), prompt, 2000)
            reply = parse_reply(raw)
            self.trace.add("thought", reply.thought or raw, actor=agent)
            if reply.action == FINISH:
                report = reply.answer or reply.thought
                self.trace.add("report", report, actor=agent)
                return report
            observation = self.tools.execute(agent, reply.action, raw)
            self.trace.add("observation", observation, actor=agent, action=reply.action)
            transcript += [
                f"Thought: {reply.thought}",
                f"Action: {reply.action}",
                f"Observation: {observation}",
            ]
        return f"{agent} stopped after {self.worker_steps} steps. Last observation: {observation}"

    def run(self, task: str = DEFAULT_TASK) -> AgentResult:
        transcript: list[str] = []
        answer = ""
        for _ in range(self.max_delegations + 2):
            raw = self.llm.ask(SUPERVISOR_SYSTEM, supervisor_prompt(task, transcript), 2000)
            reply = parse_reply(raw)
            self.trace.add("thought", reply.thought or raw, actor="supervisor")
            if reply.action == FINISH:
                answer = reply.answer or reply.thought
                break
            if reply.action != "delegate" or reply.agent not in WORKERS:
                observation = (
                    "Error: use 'Action: delegate' with 'Agent:' one of "
                    f"{', '.join(WORKERS)}, or 'Action: finish'."
                )
            elif len(self.delegations) >= self.max_delegations:
                observation = "Error: delegation budget used up. Finish now."
            else:
                self.delegations.append(reply.agent)
                self.trace.add("delegate", reply.instruction, actor=f"supervisor -> {reply.agent}")
                observation = self.run_worker(reply.agent, reply.instruction)
                if reply.agent == "reviewer":
                    self.verdict = parse_verdict(observation)
            transcript += [
                f"Thought: {reply.thought}",
                f"Action: delegate to {reply.agent or '?'}: {reply.instruction}",
                f"Observation: {observation}",
            ]
        else:
            answer = "Supervisor stopped without finishing."

        path = self.tools.artifacts.get("map")
        success = path is not None and Path(path).exists()
        return AgentResult(
            framework=self.framework,
            success=success,
            output_path=path,
            steps=self.delegations,
            summary=answer,
            trace=self.trace,
            extra={"reviewer_verdict": self.verdict, "delegations": len(self.delegations)},
        )
