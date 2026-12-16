from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


class Trace:
    """
    Records an agent's reasoning steps and writes them to a JSON log.

    Each entry is saved as it is added, so a crashed run still leaves its trace.
    Pass ``log_dir=None`` to keep the trace in memory only.
    """

    def __init__(self, agent: str, log_dir: str | Path | None = "logs", echo: bool = True):
        """
        Initialize the trace and create its log folder.

        :param agent: Name of the agent, used in the log file name
        :param log_dir: Folder for the JSON log, or None to keep the trace in memory
        :param echo: Whether to print each entry as it is added
        """
        self.agent: str = agent
        self.echo: bool = echo
        self.entries: list[dict[str, Any]] = []
        self.path: Path | None = None
        if log_dir is not None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            self.path = Path(log_dir) / f"{agent}_{stamp}.json"
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, kind: str, content: str, **extra: Any) -> dict[str, Any]:
        """
        Add an entry to the trace, print it and save the log.

        :param kind: Kind of step, such as thought, action or observation
        :param content: Text of the step
        :param extra: Extra fields to store with the entry
        :return: The new entry
        """
        entry = {
            "step": len(self.entries) + 1,
            "kind": kind,
            "content": content,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            **extra,
        }
        self.entries.append(entry)
        if self.echo:
            label = f"[{self.agent}] {kind}"
            if extra.get("actor"):
                label += f" ({extra['actor']})"
            preview = content if len(content) <= 400 else content[:400] + " ..."
            print(f"\n--- {label} ---\n{preview}")
        self.save()
        return entry

    def kinds(self) -> list[str]:
        """
        List the kind of each entry in order.

        :return: The kinds of all entries
        """
        return [entry["kind"] for entry in self.entries]

    def save(self) -> None:
        """
        Write all entries to the log file, if there is one.
        """
        if self.path is not None:
            self.path.write_text(json.dumps(self.entries, indent=2, default=str))


@dataclass
class AgentResult:
    """
    The result every framework returns, so they can be compared like for like.

    :param framework: Name of the framework
    :param success: Whether a map was made
    :param output_path: Path of the saved map, or None
    :param steps: Names of the steps the agent took
    :param summary: Final summary text from the agent
    :param trace: Reasoning trace of the run
    :param extra: Extra metrics specific to the framework
    """

    framework: str
    success: bool
    output_path: Path | None
    steps: list[str] = field(default_factory=list)
    summary: str = ""
    trace: Trace | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """
        Convert the result to a plain dictionary for JSON output.

        :return: The result fields as a dictionary
        """
        return {
            "framework": self.framework,
            "success": self.success,
            "output_path": str(self.output_path) if self.output_path else None,
            "steps": self.steps,
            "summary": self.summary,
            "trace_path": str(self.trace.path) if self.trace and self.trace.path else None,
            "reasoning_entries": len(self.trace.entries) if self.trace else 0,
            **self.extra,
        }
