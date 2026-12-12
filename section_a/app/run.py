"""Entry point: python -m app.run --input cases.jsonl --output out/

Writes out/results.jsonl (one line per case) and out/traces/<case_id>.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import anyio

from app.agents import CaseNotes, Orchestrator
from app.llm import LLM
from app.mcp_hub import MCPHub
from app.trace import Tracer

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from servers.common import IST  # noqa: E402


def safe_name(case_id: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in case_id) or "case"


def fallback(case_id: str, reason: str) -> dict:
    return {"case_id": case_id, "status": "abstained", "reason": reason,
            "final_answer": {"category": "other", "priority": "P3", "refund_eligible": False,
                             "refund_amount_inr": None, "kb_article_ids": [],
                             "reply_draft": "Sorry, we could not process this request automatically. "
                                            "A support agent will get back to you."},
            "citations": []}


async def main_async(inp: Path, out: Path, limit: int | None):
    out.mkdir(parents=True, exist_ok=True)
    (out / "traces").mkdir(exist_ok=True)
    cases = []
    for i, line in enumerate(inp.read_text(encoding="utf-8").splitlines()):
        if line.strip():
            try:
                cases.append(json.loads(line))
            except json.JSONDecodeError:
                cases.append({"case_id": f"line_{i + 1}", "_bad": True})
    if limit:
        cases = cases[:limit]

    llm = LLM(max_calls_per_case=10)
    hub = MCPHub()
    await hub.start()
    orch = Orchestrator(llm, hub)
    results = []
    try:
        for case in cases:
            cid = str(case.get("case_id") or f"case_{len(results) + 1}")
            tracer = Tracer(out / "traces" / f"{safe_name(cid)}.jsonl")
            try:
                if case.get("_bad"):
                    raise ValueError("input line is not valid JSON")
                inp_obj = case.get("input") or {}
                text = str(inp_obj.get("text") or "").strip()
                as_of = inp_obj.get("as_of") or datetime.now(IST).isoformat(timespec="seconds")
                if not text:
                    raise ValueError("empty message text")
                res = await orch.handle(CaseNotes(cid, text, as_of), tracer)
            except Exception as e:  # noqa: BLE001 - one bad case must not stop the run
                tracer.log("orchestrator", "error", None, {"error": f"{type(e).__name__}: {e}"[:300]}, "failed")
                res = fallback(cid, f"{type(e).__name__}: {e}"[:200])
                tracer.log("orchestrator", "final", None, res, "abstained")
            finally:
                tracer.close()
            results.append(res)
            print(f"{cid}: {res['status']} {res['final_answer'].get('category')} "
                  f"{res['final_answer'].get('priority')} amount={res['final_answer'].get('refund_amount_inr')} "
                  f"llm_calls={llm.calls}", file=sys.stderr)
    finally:
        await hub.close()
    with (out / "results.jsonl").open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return results


def main():
    ap = argparse.ArgumentParser(description="Saathi Mart multi-agent support system")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    anyio.run(main_async, a.input, a.output, a.limit)


if __name__ == "__main__":
    main()
