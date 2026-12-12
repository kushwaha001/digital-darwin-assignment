"""Starts the three MCP servers over stdio and routes tool calls to them, with retries and tracing."""
from __future__ import annotations

import json
import os
import sys
import time
from contextlib import AsyncExitStack
from pathlib import Path

import anyio
from mcp import ClientSession, StdioServerParameters, stdio_client

ROOT = Path(__file__).resolve().parent.parent
SERVERS = ["helpdesk_kb", "crm_db", "refund_policy"]


class ToolFailure(RuntimeError):
    pass


class MCPHub:
    def __init__(self, retries: int = 2, timeout_s: float = 20.0):
        self.retries = retries
        self.timeout_s = timeout_s
        self.sessions: dict[str, ClientSession] = {}
        self.tool_server: dict[str, str] = {}
        self.tool_specs: dict[str, dict] = {}
        self._stack = AsyncExitStack()

    async def start(self):
        env = {k: v for k, v in os.environ.items() if k in ("DATA_DB", "DOCS_DIR", "PATH", "PYTHONPATH")}
        env.setdefault("DATA_DB", str(ROOT / "data" / "saathi.db"))
        env.setdefault("DOCS_DIR", str(ROOT / "data" / "kb"))
        for name in SERVERS:
            params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "servers" / f"{name}.py")],
                                           env=env, cwd=str(ROOT))
            read, write = await self._stack.enter_async_context(stdio_client(params))
            sess = await self._stack.enter_async_context(ClientSession(read, write))
            await sess.initialize()
            self.sessions[name] = sess
            for tool in (await sess.list_tools()).tools:
                self.tool_server[tool.name] = name
                self.tool_specs[tool.name] = {"type": "function", "function": {
                    "name": tool.name, "description": tool.description or "",
                    "parameters": getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", {})}}

    async def close(self):
        await self._stack.aclose()

    def openai_tools(self, servers: list[str]) -> list[dict]:
        return [spec for t, spec in self.tool_specs.items() if self.tool_server[t] in servers]

    async def call(self, tool: str, args: dict, tracer, agent: str) -> dict:
        """Call a tool with retries. Raises ToolFailure after the last failed attempt."""
        if tool not in self.tool_server:
            tracer.log(agent, "error", tool, args, "unknown_tool", 0)
            raise ToolFailure(f"unknown tool {tool}")
        sess = self.sessions[self.tool_server[tool]]
        last = None
        for attempt in range(1 + self.retries):
            tracer.log(agent, "tool_call", tool, {**args, "_attempt": attempt + 1} if attempt else args, "sent")
            t0 = time.perf_counter()
            try:
                with anyio.fail_after(self.timeout_s):
                    if os.environ.get("FAULT_INJECT_TOOL") == tool and attempt < int(os.environ.get("FAULT_INJECT_TIMES", "99")):
                        raise RuntimeError("injected fault")
                    res = await sess.call_tool(tool, args)
                ms = (time.perf_counter() - t0) * 1000
                if getattr(res, "is_error", False) or getattr(res, "isError", False):
                    # The server answered but rejected the call (bad arguments). Retrying the same
                    # arguments cannot help, so hand the error back to the agent as a result.
                    detail = "; ".join(getattr(c, "text", "") for c in res.content)[:300]
                    tracer.log(agent, "error", tool, {"error": detail}, "tool_error", ms)
                    return {"error": "tool_rejected_call", "detail": detail}
                text = "".join(getattr(c, "text", "") for c in res.content)
                try:
                    data = json.loads(text) if text else {}
                except json.JSONDecodeError:
                    data = {"text": text}
                tracer.log(agent, "tool_result", tool, _short(data), "ok", ms)
                return data
            except Exception as e:  # timeout, transport or server error
                ms = (time.perf_counter() - t0) * 1000
                last = e
                tracer.log(agent, "error", tool, {"error": str(e)[:200], "attempt": attempt + 1}, "failed", ms)
                await anyio.sleep(0.3 * (attempt + 1))
        raise ToolFailure(f"{tool} failed after {1 + self.retries} attempts: {last}")


def _short(data, limit: int = 1500):
    s = json.dumps(data, ensure_ascii=False, default=str)
    return data if len(s) <= limit else {"truncated": s[:limit]}
