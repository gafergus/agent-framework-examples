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
    """
    Multi-agent ReAct team written in plain Python, with no orchestration framework.

    The supervisor's ReAct loop is the outer loop. Each of its actions runs one worker's
    ReAct loop to completion, and the worker's final answer becomes the supervisor's
    Observation. LangGraphReActTeam runs the same team as a LangGraph state graph.
    """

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
        """
        Initialize the ReAct team.

        :param llm: Model client; a default LLM when None
        :param toolkit: Census toolkit; a default CensusToolkit when None
        :param log_dir: Directory for the trace log, or None for no log file
        :param echo: Whether to print trace steps as they happen
        :param max_delegations: Most delegations the supervisor may make
        :param worker_steps: Most actions one worker may take per delegation
        """
        self.llm: LLM = llm or LLM()
        self.tools: TeamTools = TeamTools(toolkit or CensusToolkit(), self.map_filename)
        self.trace: Trace = Trace("react_team_custom", log_dir, echo)
        self.max_delegations: int = max_delegations
        self.worker_steps: int = worker_steps
        self.delegations: list[str] = []
        self.verdict: str = "none"

    def run_worker(self, agent: str, instruction: str) -> str:
        """
        Run one worker's ReAct loop.

        :param agent: Worker name
        :param instruction: Instruction the supervisor delegated
        :return: The worker's final report
        """
        transcript: list[str] = []
        observation = ""
        for _ in range(self.worker_steps):
            prompt = worker_prompt(agent, instruction, self.tools.listing(), transcript)
            response = self.llm.ask(worker_system(agent), prompt, 2000)
            reply = parse_reply(response)
            self.trace.add("thought", reply.thought or response, actor=agent)
            if reply.action == FINISH:
                report = reply.answer or reply.thought
                self.trace.add("report", report, actor=agent)
                return report
            observation = self.tools.execute(agent, reply.action, response)
            self.trace.add("observation", observation, actor=agent, action=reply.action)
            transcript += [
                f"Thought: {reply.thought}",
                f"Action: {reply.action}",
                f"Observation: {observation}",
            ]
        return f"{agent} stopped after {self.worker_steps} steps. Last observation: {observation}"

    def run(self, task: str = DEFAULT_TASK) -> AgentResult:
        """
        Run the supervisor's ReAct loop until it finishes or runs out of turns.

        :param task: The overall task for the team
        :return: The result with map path, delegations and reviewer verdict
        """
        transcript: list[str] = []
        answer = ""
        for _ in range(self.max_delegations + 2):
            response = self.llm.ask(SUPERVISOR_SYSTEM, supervisor_prompt(task, transcript), 2000)
            reply = parse_reply(response)
            self.trace.add("thought", reply.thought or response, actor="supervisor")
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
