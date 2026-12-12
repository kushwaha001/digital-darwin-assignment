"""One JSONL trace file per case. Each line: step, agent, event, tool, args, status, latency_ms."""
from __future__ import annotations

import json
from pathlib import Path

EVENTS = {"plan", "delegate", "tool_call", "tool_result", "final", "error"}


class Tracer:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.step = 0
        self.fh = self.path.open("w", encoding="utf-8")

    def log(self, agent: str, event: str, tool: str | None = None, args=None, status: str = "ok",
            latency_ms: float = 0.0):
        assert event in EVENTS, event
        self.step += 1
        rec = {"step": self.step, "agent": agent, "event": event, "tool": tool, "args": args,
               "status": status, "latency_ms": round(float(latency_ms), 1)}
        self.fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        self.fh.flush()

    def close(self):
        if not self.fh.closed:
            self.fh.close()
