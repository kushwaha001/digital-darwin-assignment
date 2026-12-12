"""Run the 20 test cases and score them. Writes eval/results.json.

Metrics
- answer_accuracy: share of all cases where status matches and, for answered cases, category, priority,
  refund_eligible and refund_amount_inr (within Rs 1) all match.
- abstain_accuracy: among cases expected to be abstained or needs_clarification, share with the right status.
  false_abstain_rate: share of answerable cases that the system did not answer.
- subagent_accuracy: share of cases where every expected sub-agent was delegated to (from the trace).
- tool_choice_accuracy: share of cases where every expected tool group was called (from the trace).
- citation_accuracy: share of answered cases where all expected citations are present, every citation exists
  in the data, and (if expected) at least one acceptable KB article is cited.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def valid_citation(c: str, con, kb_dir: Path) -> bool:
    if c.startswith("KB-"):
        return (kb_dir / f"{c}.md").exists()
    if ":" in c:
        table, key = c.split(":", 1)
        col = {"orders": "order_id", "refunds": "refund_id", "customers": "customer_id"}.get(table)
        if col:
            return con.execute(f"SELECT 1 FROM {table} WHERE {col}=?", (key,)).fetchone() is not None
    return False


def trace_info(path: Path) -> tuple[set, set]:
    agents, tools = set(), set()
    if path.exists():
        for line in load_jsonl(path):
            if line["event"] == "delegate" and isinstance(line.get("args"), dict):
                agents.add(line["args"].get("to"))
            if line["event"] == "tool_call" and line.get("tool"):
                tools.add(line["tool"])
    return agents, tools


def score(cases, results, out_dir: Path) -> dict:
    db = os.environ.get("DATA_DB") or str(ROOT / "data" / "saathi.db")
    kb_dir = Path(os.environ.get("DOCS_DIR") or ROOT / "data" / "kb")
    con = sqlite3.connect(db)
    by_id = {r["case_id"]: r for r in results}
    per_case, n = [], len(cases)
    tot = {"answer": 0, "abst_exp": 0, "abst_ok": 0, "ans_exp": 0, "false_abst": 0, "agents": 0, "tools": 0,
           "cite_n": 0, "cite_ok": 0}
    for c in cases:
        e, r = c["expected"], by_id.get(c["case_id"], {})
        fa = r.get("final_answer", {})
        status_ok = r.get("status") == e["status"]
        fields_ok = True
        if e["status"] == "answered":
            tot["ans_exp"] += 1
            if r.get("status") != "answered":
                tot["false_abst"] += 1
            amt_e, amt_r = e["refund_amount_inr"], fa.get("refund_amount_inr")
            amt_ok = (amt_e is None and amt_r is None) or (
                amt_e is not None and amt_r is not None and abs(float(amt_e) - float(amt_r)) <= 1.0)
            fields_ok = (fa.get("category") == e["category"] and fa.get("priority") == e["priority"]
                         and bool(fa.get("refund_eligible")) == e["refund_eligible"] and amt_ok)
        else:
            tot["abst_exp"] += 1
            tot["abst_ok"] += int(status_ok)
        correct = status_ok and fields_ok
        tot["answer"] += int(correct)

        agents, tools = trace_info(out_dir / "traces" / f"{c['case_id']}.jsonl")
        ag_ok = set(e["agents"]) <= agents
        tl_ok = all(any(t in tools for t in grp) for grp in e["tools"])
        tot["agents"] += int(ag_ok)
        tot["tools"] += int(tl_ok)

        cite_ok = None
        if e["status"] == "answered":
            cites = r.get("citations", [])
            have_req = set(e["citations"]) <= set(cites)
            all_valid = all(valid_citation(x, con, kb_dir) for x in cites)
            kb_ok = (not e["kb_any"]) or any(x in e["kb_any"] for x in cites)
            cite_ok = have_req and all_valid and kb_ok
            tot["cite_n"] += 1
            tot["cite_ok"] += int(cite_ok)
        per_case.append({"case_id": c["case_id"], "expected_status": e["status"], "got_status": r.get("status"),
                         "correct": correct, "subagents_ok": ag_ok, "tools_ok": tl_ok, "citations_ok": cite_ok,
                         "got": fa, "expected": {k: e[k] for k in ("category", "priority", "refund_eligible",
                                                                    "refund_amount_inr")},
                         "agents_called": sorted(a for a in agents if a), "tools_called": sorted(tools)})
    return {
        "n_cases": n,
        "answer_accuracy": round(tot["answer"] / n, 3),
        "abstain_accuracy": round(tot["abst_ok"] / max(tot["abst_exp"], 1), 3),
        "correct_abstained": f"{tot['abst_ok']}/{tot['abst_exp']}",
        "false_abstain_rate": round(tot["false_abst"] / max(tot["ans_exp"], 1), 3),
        "subagent_accuracy": round(tot["agents"] / n, 3),
        "tool_choice_accuracy": round(tot["tools"] / n, 3),
        "citation_accuracy": round(tot["cite_ok"] / max(tot["cite_n"], 1), 3),
        "llm_model": os.environ.get("LLM_MODEL", ""),
        "per_case": per_case,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=str(ROOT / "data" / "test_cases.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "out_eval"))
    ap.add_argument("--skip-run", action="store_true", help="score an existing run only")
    ap.add_argument("--results-file", default=str(ROOT / "eval" / "results.json"))
    a = ap.parse_args()
    cases = load_jsonl(Path(a.cases))
    out = Path(a.out)
    if not a.skip_run:
        out.mkdir(parents=True, exist_ok=True)
        inp = out / "cases_input.jsonl"
        inp.write_text("".join(json.dumps({"case_id": c["case_id"], "input": c["input"]}, ensure_ascii=False) + "\n"
                               for c in cases), encoding="utf-8")
        subprocess.run([sys.executable, "-m", "app.run", "--input", str(inp), "--output", str(out)],
                       cwd=ROOT, check=True)
    res = score(cases, load_jsonl(out / "results.jsonl"), out)
    dest = Path(a.results_file)
    dest.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per_case"}, indent=2))
    for pc in res["per_case"]:
        if not (pc["correct"] and pc["subagents_ok"] and pc["tools_ok"] and pc["citations_ok"] in (True, None)):
            print("MISS", pc["case_id"], pc["got_status"], pc["got"].get("category"), pc["got"].get("priority"),
                  pc["got"].get("refund_amount_inr"), "| expected", pc["expected_status"], pc["expected"],
                  "| agents", pc["subagents_ok"], "tools", pc["tools_ok"], "cites", pc["citations_ok"])


if __name__ == "__main__":
    main()
