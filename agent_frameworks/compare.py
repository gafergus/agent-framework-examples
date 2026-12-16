from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.image as mpimg
from matplotlib.figure import Figure
from tabulate import tabulate

from .census import CensusToolkit
from .cot import ChainOfThoughtAgent
from .llm import LLM
from .mrkl import MRKLAgent
from .multi_agent import MultiAgentTeam
from .react import ReActAgent
from .react_team_custom import ReActTeam
from .react_team_langgraph import LangGraphReActTeam

FRAMEWORKS: dict[str, Any] = {
    "react": ReActAgent,
    "mrkl": MRKLAgent,
    "cot": ChainOfThoughtAgent,
    "multi": MultiAgentTeam,
    "react-team": ReActTeam,
    "react-team-langgraph": LangGraphReActTeam,
}

# The method behind each framework, and the agents in each team, shown under its map.
PANEL_NOTES = {
    "react": "Method: ReAct loop (Thought, Action, Observation)\nAgents: 1",
    "mrkl": "Method: MRKL router picks the module order once\nAgents: 1 (router + modules)",
    "cot": "Method: chain-of-thought plan, analysis before each step\nAgents: 1",
    "multi": "Method: ReAct-style tool-use loops (thinking not shown),\n"
    "orchestrator delegates to specialists\n"
    "Agents: orchestrator + data_engineer, gis_analyst, cartographer, reviewer",
    "react-team": "Method: ReAct supervisor and ReAct workers, Python loops\n"
    "Agents: supervisor + data_engineer, gis_analyst, cartographer, reviewer",
    "react-team-langgraph": "Method: ReAct supervisor and ReAct workers, LangGraph graph\n"
    "Agents: supervisor + data_engineer, gis_analyst, cartographer, reviewer",
}

CHARACTERISTICS = [
    ("ReAct", "1 agent", "Model, every turn", "Text Thought/Action", "Hand-written loop"),
    ("MRKL", "1 agent (router + modules)", "Router, once", "Python modules", "Hand-written"),
    ("Chain-of-Thought", "1 agent", "Planner, once", "Python operations", "Hand-written"),
    (
        "Multi-agent",
        "5 (orchestrator + 4)",
        "Orchestrator, every turn",
        "Native tool use",
        "Hand-written tool loop",
    ),
    (
        "ReAct team (custom)",
        "5 (supervisor + 4)",
        "Supervisor, every turn",
        "Text Thought/Action",
        "Two nested Python loops",
    ),
    (
        "ReAct team (LangGraph)",
        "5 (supervisor + 4)",
        "Supervisor, every turn",
        "Text Thought/Action",
        "LangGraph StateGraph + subgraphs",
    ),
]


def run_framework(
    key: str,
    *,
    client: Any = None,
    toolkit: CensusToolkit | None = None,
    log_dir: str | Path | None = "logs",
    echo: bool = True,
    model: str | None = None,
) -> dict[str, Any]:
    """
    Run one framework with its own LLM wrapper and return its metrics record.

    Errors are caught and recorded, so one failing framework does not stop a comparison.

    :param key: Framework key in FRAMEWORKS
    :param client: Anthropic client, or None to build one from the environment
    :param toolkit: Census toolkit for the agent
    :param log_dir: Folder for reasoning traces
    :param echo: Whether to print each reasoning step
    :param model: Model ID override
    :return: The metrics record for the run
    """
    llm = LLM(client=client, model=model)
    agent = FRAMEWORKS[key](llm=llm, toolkit=toolkit, log_dir=log_dir, echo=echo)
    start = time.perf_counter()
    try:
        record = agent.run().as_dict()
    except Exception as exc:
        record = {
            "framework": agent.framework,
            "success": False,
            "output_path": None,
            "steps": [],
            "summary": f"{type(exc).__name__}: {exc}",
        }
    record["key"] = key
    record["seconds"] = round(time.perf_counter() - start, 1)
    record["model"] = llm.model
    record.update(llm.usage.as_dict())
    return record


def run_comparison(
    keys: list[str] | None = None,
    *,
    results_dir: str | Path = "agent_results",
    client: Any = None,
    toolkit: CensusToolkit | None = None,
    log_dir: str | Path | None = "logs",
    echo: bool = True,
    model: str | None = None,
) -> Path:
    """
    Run each framework and save metrics.json and charts to a timestamped folder.

    :param keys: Framework keys to run, defaults to all
    :param results_dir: Folder for the results
    :param client: Anthropic client, or None to build one from the environment
    :param toolkit: Census toolkit for the agents
    :param log_dir: Folder for reasoning traces
    :param echo: Whether to print each reasoning step
    :param model: Model ID override
    :return: Path of the results folder
    """
    folder = Path(results_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for key in keys or list(FRAMEWORKS):
        print(f"\n{'=' * 70}\nRunning {key}\n{'=' * 70}")
        records.append(
            run_framework(
                key, client=client, toolkit=toolkit, log_dir=log_dir, echo=echo, model=model
            )
        )
    (folder / "metrics.json").write_text(json.dumps(records, indent=2, default=str))
    write_charts(records, folder)
    return folder


def load_latest(results_dir: str | Path = "agent_results") -> tuple[Path, list[dict[str, Any]]]:
    """
    Load the most recent saved comparison.

    :param results_dir: Folder that holds the comparison results
    :return: The results folder and its metrics records
    :raises FileNotFoundError: when no saved comparison exists
    """
    folders = sorted(metrics_path for metrics_path in Path(results_dir).glob("*/metrics.json"))
    if not folders:
        raise FileNotFoundError(
            f"No saved comparison under {results_dir}/. Run a comparison first."
        )
    latest = folders[-1]
    return latest.parent, json.loads(latest.read_text())


def report(records: list[dict[str, Any]]) -> str:
    """
    Format the metrics, failures and framework design as text tables.

    :param records: Metrics records from a comparison
    :return: The report text
    """
    rows = [
        [
            record["framework"],
            "yes" if record.get("success") else "no",
            record.get("seconds", ""),
            record.get("llm_calls", ""),
            record.get("input_tokens", ""),
            record.get("output_tokens", ""),
            record.get("reasoning_entries", ""),
        ]
        for record in records
    ]
    metrics = tabulate(
        rows,
        headers=[
            "Framework",
            "Map made",
            "Seconds",
            "LLM calls",
            "Input tok",
            "Output tok",
            "Trace entries",
        ],
        tablefmt="github",
    )
    design = tabulate(
        CHARACTERISTICS,
        headers=[
            "Framework",
            "Agents",
            "Who picks the next step",
            "Action interface",
            "Orchestration",
        ],
        tablefmt="github",
    )
    failures = [
        f"- {record['framework']}: {(record.get('summary') or 'no map was produced')[:300]}"
        for record in records
        if not record.get("success")
    ]
    failed = "\n\nFailures:\n" + "\n".join(failures) if failures else ""
    return f"{metrics}{failed}\n\n{design}"


def write_charts(records: list[dict[str, Any]], folder: Path) -> None:
    """
    Save a metrics bar chart and a side-by-side image of the maps.

    :param records: Metrics records from a comparison
    :param folder: Folder to save the images in
    """
    names = [record["framework"] for record in records]
    fig = Figure(figsize=(14, 4))
    for i, (field, label) in enumerate(
        [
            ("seconds", "Wall-clock seconds"),
            ("llm_calls", "LLM calls"),
            ("output_tokens", "Output tokens"),
        ]
    ):
        ax = fig.add_subplot(1, 3, i + 1)
        ax.bar(names, [record.get(field) or 0 for record in records], color="#4C72B0")
        ax.set_title(label)
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(folder / "metrics.png", dpi=120)

    maps = [
        (record["framework"], record.get("key"), record["output_path"])
        for record in records
        if record.get("output_path") and Path(record["output_path"]).exists()
    ]
    if not maps:
        return
    columns = min(3, len(maps))
    rows = -(-len(maps) // columns)
    fig = Figure(figsize=(9 * columns, 6.9 * rows))
    for i, (name, key, path) in enumerate(maps):
        ax = fig.add_subplot(rows, columns, i + 1)
        ax.imshow(mpimg.imread(path))
        title = name
        if key in PANEL_NOTES:
            title += "\n" + PANEL_NOTES[key]
        ax.set_title(title, fontsize=15)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(folder / "maps.png", dpi=150)
