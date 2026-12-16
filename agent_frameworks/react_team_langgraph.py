"""Multi-agent ReAct team on LangGraph.

The same team as ``react_team_custom.py`` (same prompts, workers and tools),
but LangGraph owns the control flow:

* The parent graph has a ``supervisor`` node and one node per worker. A
  conditional edge routes from the supervisor to the worker it chose, or to END.
  Every worker node has an edge back to the supervisor.
* Each worker node is itself a compiled subgraph, its own ReAct loop:
  ``think`` (one LLM call) -> ``act`` (run the chosen action) -> ``think`` ...
  until the worker finishes or uses up its steps.
* All coordination lives in the typed graph state (transcripts, the current
  delegation, the last report). Data frames stay in the shared workspace, out
  of the state and out of the prompts.

LangGraph only orchestrates here. Every model call goes through the same
Anthropic SDK wrapper as the other frameworks, so the comparison isolates the
orchestration layer. ``LangGraphReActTeam(...).mermaid()`` draws the graph.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph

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


class TeamState(TypedDict, total=False):
    task: str
    supervisor_transcript: list[str]
    supervisor_turns: int
    delegations: list[str]
    next_agent: str  # a worker name, "supervisor" (retry) or "end"
    instruction: str
    pending_observation: str  # what the supervisor sees on its next turn
    answer: str
    # the current worker's loop
    worker_transcript: list[str]
    worker_steps: int
    worker_reply: str
    worker_action: str
    worker_done: bool


class LangGraphReActTeam:
    framework = "ReAct team (LangGraph)"
    map_filename = "us_population_density_react_team_langgraph.png"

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
        self.trace = Trace("react_team_langgraph", log_dir, echo)
        self.max_delegations = max_delegations
        self.worker_steps = worker_steps
        self.verdict = "none"
        self.graph = self._build_graph()

    # ------------------------------------------------------------------ supervisor

    def _supervisor(self, state: TeamState) -> dict[str, Any]:
        transcript = list(state.get("supervisor_transcript", []))
        if state.get("pending_observation"):
            transcript.append(f"Observation: {state['pending_observation']}")
        turns = state.get("supervisor_turns", 0) + 1
        delegations = list(state.get("delegations", []))
        if turns > self.max_delegations + 2:
            return {
                "next_agent": "end",
                "answer": "Supervisor stopped without finishing.",
                "supervisor_turns": turns,
            }

        raw = self.llm.ask(SUPERVISOR_SYSTEM, supervisor_prompt(state["task"], transcript), 2000)
        reply = parse_reply(raw)
        self.trace.add("thought", reply.thought or raw, actor="supervisor")
        transcript.append(f"Thought: {reply.thought}")
        update: dict[str, Any] = {"supervisor_turns": turns, "pending_observation": ""}

        if reply.action == FINISH:
            transcript.append("Action: finish")
            return {
                **update,
                "supervisor_transcript": transcript,
                "next_agent": "end",
                "answer": reply.answer or reply.thought,
            }

        transcript.append(f"Action: delegate to {reply.agent or '?'}: {reply.instruction}")
        if reply.action != "delegate" or reply.agent not in WORKERS:
            error = (
                f"Error: use 'Action: delegate' with 'Agent:' one of {', '.join(WORKERS)}, "
                "or 'Action: finish'."
            )
            return {
                **update,
                "supervisor_transcript": transcript,
                "next_agent": "supervisor",
                "pending_observation": error,
            }
        if len(delegations) >= self.max_delegations:
            return {
                **update,
                "supervisor_transcript": transcript,
                "next_agent": "supervisor",
                "pending_observation": "Error: delegation budget used up. Finish now.",
            }

        self.trace.add("delegate", reply.instruction, actor=f"supervisor -> {reply.agent}")
        return {
            **update,
            "supervisor_transcript": transcript,
            "delegations": [*delegations, reply.agent],
            "next_agent": reply.agent,
            "instruction": reply.instruction,
            # a fresh, isolated context for the worker
            "worker_transcript": [],
            "worker_steps": 0,
            "worker_done": False,
        }

    @staticmethod
    def _route_from_supervisor(state: TeamState) -> str:
        target = state.get("next_agent", "end")
        return END if target == "end" else target

    # ------------------------------------------------------------------ workers

    def _worker_graph(self, agent: str) -> Any:
        """One worker's ReAct loop as a compiled subgraph: think <-> act."""

        def think(state: TeamState) -> dict[str, Any]:
            transcript = state.get("worker_transcript", [])
            prompt = worker_prompt(agent, state["instruction"], self.tools.listing(), transcript)
            raw = self.llm.ask(worker_system(agent), prompt, 2000)
            reply = parse_reply(raw)
            self.trace.add("thought", reply.thought or raw, actor=agent)
            lines = [*transcript, f"Thought: {reply.thought}", f"Action: {reply.action}"]
            if reply.action == FINISH:
                report = reply.answer or reply.thought
                self.trace.add("report", report, actor=agent)
                if agent == "reviewer":
                    self.verdict = parse_verdict(report)
                return {
                    "worker_transcript": lines,
                    "worker_done": True,
                    "pending_observation": report,
                }
            return {"worker_transcript": lines, "worker_reply": raw, "worker_action": reply.action}

        def act(state: TeamState) -> dict[str, Any]:
            observation = self.tools.execute(agent, state["worker_action"], state["worker_reply"])
            self.trace.add("observation", observation, actor=agent, action=state["worker_action"])
            steps = state.get("worker_steps", 0) + 1
            update: dict[str, Any] = {
                "worker_transcript": [*state["worker_transcript"], f"Observation: {observation}"],
                "worker_steps": steps,
            }
            if steps >= self.worker_steps:
                update["worker_done"] = True
                update["pending_observation"] = (
                    f"{agent} stopped after {steps} steps. Last observation: {observation}"
                )
            return update

        def after(state: TeamState) -> str:
            return END if state.get("worker_done") else "next"

        builder = StateGraph(TeamState)
        builder.add_node("think", think)
        builder.add_node("act", act)
        builder.add_edge(START, "think")
        builder.add_conditional_edges("think", after, {END: END, "next": "act"})
        builder.add_conditional_edges("act", after, {END: END, "next": "think"})
        return builder.compile()

    # ------------------------------------------------------------------ graph

    def _build_graph(self) -> Any:
        builder = StateGraph(TeamState)
        builder.add_node("supervisor", self._supervisor)
        for agent in WORKERS:
            builder.add_node(agent, self._worker_graph(agent))
            builder.add_edge(agent, "supervisor")
        builder.add_edge(START, "supervisor")
        builder.add_conditional_edges(
            "supervisor",
            self._route_from_supervisor,
            {END: END, "supervisor": "supervisor", **{agent: agent for agent in WORKERS}},
        )
        return builder.compile()

    def mermaid(self) -> str:
        """Mermaid source for the graph, worker subgraphs expanded."""
        return self.graph.get_graph(xray=1).draw_mermaid()

    def run(self, task: str = DEFAULT_TASK) -> AgentResult:
        # Every supervisor turn and every worker step is a graph step; leave headroom.
        limit = (self.max_delegations + 3) * (2 * self.worker_steps + 4)
        state: dict[str, Any] = {}
        try:
            state = self.graph.invoke({"task": task}, {"recursion_limit": limit})
            answer = state.get("answer", "")
        except GraphRecursionError as exc:
            answer = f"Graph stopped: {exc}"
            self.trace.add("error", answer, actor="langgraph")

        path = self.tools.artifacts.get("map")
        success = path is not None and Path(path).exists()
        delegations = state.get("delegations", [])
        return AgentResult(
            framework=self.framework,
            success=success,
            output_path=path,
            steps=delegations,
            summary=answer,
            trace=self.trace,
            extra={"reviewer_verdict": self.verdict, "delegations": len(delegations)},
        )
