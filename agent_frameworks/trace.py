"""Reasoning traces and the result object every framework returns."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


class Trace:
    """An ordered record of what an agent thought and did.

    Each entry is written to ``<log_dir>/<agent>_<timestamp>.json`` as it is added,
    so a crashed run still leaves its trace behind. Pass ``log_dir=None`` to keep
    the trace in memory only.
    """

    def __init__(self, agent: str, log_dir: str | Path | None = "logs", echo: bool = True):
        self.agent = agent
        self.echo = echo
        self.entries: list[dict[str, Any]] = []
        self.path: Path | None = None
        if log_dir is not None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            self.path = Path(log_dir) / f"{agent}_{stamp}.json"
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, kind: str, content: str, **extra: Any) -> dict[str, Any]:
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
        return [entry["kind"] for entry in self.entries]

    def save(self) -> None:
        if self.path is not None:
            self.path.write_text(json.dumps(self.entries, indent=2, default=str))


@dataclass
class AgentResult:
    """What every framework returns, so they can be compared like for like."""

    framework: str
    success: bool
    output_path: Path | None
    steps: list[str] = field(default_factory=list)
    summary: str = ""
    trace: Trace | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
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
