"""OpenAI-compatible chat client with a hard per-case call budget.

Settings come from LLM_BASE_URL, LLM_API_KEY and LLM_MODEL. Works with any OpenAI-compatible
endpoint, including local Ollama (http://localhost:11434/v1). LLM_MODEL=offline-stub selects the
scripted test double in app/stub_llm.py, which needs no network and exists only to test the plumbing.
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid


class BudgetExceeded(RuntimeError):
    pass


THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def extract_json(text: str):
    """Return the first JSON object found in text, or None."""
    if not text:
        return None
    text = THINK_RE.sub("", text).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


class LLM:
    def __init__(self, max_calls_per_case: int = 10):
        self.model = os.environ.get("LLM_MODEL", "").strip() or "qwen3:8b"
        self.base_url = os.environ.get("LLM_BASE_URL", "").strip() or "http://localhost:11434/v1"
        self.api_key = os.environ.get("LLM_API_KEY", "").strip() or "not-needed"
        self.temperature = float(os.environ.get("LLM_TEMPERATURE", "0"))
        self.timeout = float(os.environ.get("LLM_TIMEOUT", "120"))
        # Optional, e.g. "none" turns off Qwen3 thinking on Ollama (much faster on a small GPU)
        self.reasoning_effort = os.environ.get("LLM_REASONING_EFFORT", "").strip() or None
        self.max_calls = max_calls_per_case
        self.calls = 0
        self.stub = None
        self.client = None
        if self.model == "offline-stub":
            from app.stub_llm import StubLLM
            self.stub = StubLLM()
        else:
            from openai import OpenAI
            self.client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout, max_retries=0)

    def reset(self):
        self.calls = 0

    @property
    def remaining(self) -> int:
        return self.max_calls - self.calls

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """One LLM call. Returns {"content": str, "tool_calls": [{"id","name","arguments"}]}."""
        if self.calls >= self.max_calls:
            raise BudgetExceeded(f"LLM budget of {self.max_calls} calls per case used up")
        self.calls += 1
        if self.stub is not None:
            return self.stub.chat(messages, tools)
        last_err = None
        for attempt in range(2):  # one retry inside the same budgeted call
            try:
                kwargs = {"model": self.model, "messages": messages, "temperature": self.temperature}
                if tools:
                    kwargs["tools"] = tools
                if self.reasoning_effort:
                    kwargs["reasoning_effort"] = self.reasoning_effort
                resp = self.client.chat.completions.create(**kwargs)
                msg = resp.choices[0].message
                return self._normalise(msg.content or "", msg.tool_calls or [], tools)
            except Exception as e:  # network or server error
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"LLM call failed: {last_err}")

    @staticmethod
    def _normalise(content: str, raw_calls, tools) -> dict:
        calls = []
        for tc in raw_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append({"id": tc.id or f"call_{uuid.uuid4().hex[:8]}", "name": tc.function.name, "arguments": args})
        content = THINK_RE.sub("", content).strip()
        # Some small or local models write tool calls as text. Accept {"tool": ..., "arguments": {...}}.
        if not calls and tools:
            obj = extract_json(content)
            names = {t["function"]["name"] for t in tools}
            if isinstance(obj, dict):
                cand = obj.get("tool_calls") if isinstance(obj.get("tool_calls"), list) else [obj]
                for c in cand:
                    if isinstance(c, dict):
                        name = c.get("tool") or c.get("name")
                        if name in names:
                            calls.append({"id": f"call_{uuid.uuid4().hex[:8]}", "name": name,
                                          "arguments": c.get("arguments") or c.get("args") or {}})
                if calls:
                    content = ""
        return {"content": content, "tool_calls": calls}
