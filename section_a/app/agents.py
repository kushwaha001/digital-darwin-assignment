"""Orchestrator and the three sub-agents.

Agents talk through JSON messages {from, to, goal, inputs} and write to shared per-case notes.
Sub-agents choose their own MCP tools through the LLM's tool calling. Final numbers (eligibility,
amount, escalation) are read from the actual tool results stored in the notes, never from the LLM's prose,
so the model cannot invent a refund figure.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from app import prompts
from app.llm import LLM, BudgetExceeded, extract_json
from app.mcp_hub import MCPHub, ToolFailure

CATEGORIES = {"late_delivery", "damaged_item", "missing_item", "wrong_item", "refund_status", "other"}
REFUND_CATEGORIES = {"damaged_item", "missing_item", "wrong_item"}
CRITICAL_SERVERS = {"crm_db", "refund_policy"}


@dataclass
class CaseNotes:
    """Shared notes for one case. Every agent reads them and appends to them."""
    case_id: str
    text: str
    as_of: str
    messages: list = field(default_factory=list)      # JSON hand-offs between agents
    tool_results: list = field(default_factory=list)  # {"agent","tool","args","result"}
    failures: list = field(default_factory=list)
    triage: dict = field(default_factory=dict)
    agent_outputs: dict = field(default_factory=dict)

    def results(self, tool: str) -> list[dict]:
        return [r for r in self.tool_results if r["tool"] == tool]

    def view(self) -> dict:
        """Compact view handed to sub-agents."""
        facts = [{"tool": r["tool"], "args": r["args"], "result": r["result"]} for r in self.tool_results
                 if r["tool"] not in ("kb_search", "kb_get_article")]
        return {"case_text": self.text, "as_of": self.as_of, "triage": self.triage, "facts": facts}


class SubAgent:
    def __init__(self, name: str, system: str, servers: list[str], max_turns: int):
        self.name, self.system, self.servers, self.max_turns = name, system, servers, max_turns

    async def run(self, msg: dict, notes: CaseNotes, llm: LLM, hub: MCPHub, tracer) -> dict:
        tools = hub.openai_tools(self.servers)
        messages = [{"role": "system", "content": self.system},
                    {"role": "user", "content": json.dumps({"message": msg, "shared_notes": notes.view()},
                                                           ensure_ascii=False, default=str)}]
        final = None
        for turn in range(self.max_turns):
            if llm.remaining <= 0:
                break
            resp = llm.chat(messages, tools)
            if not resp["tool_calls"]:
                final = extract_json(resp["content"])
                break
            messages.append({"role": "assistant", "content": resp["content"] or None, "tool_calls": [
                {"id": c["id"], "type": "function",
                 "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}} for c in resp["tool_calls"]]})
            for c in resp["tool_calls"]:
                props = hub.tool_specs.get(c["name"], {}).get("function", {}).get("parameters", {}).get("properties", {})
                if "as_of" in props:
                    # as_of is fixed by the case, not chosen by the model; small models garble timestamps
                    c["arguments"] = {**(c["arguments"] or {}), "as_of": notes.as_of}
                try:
                    result = await hub.call(c["name"], c["arguments"], tracer, self.name)
                except ToolFailure as e:
                    server = hub.tool_server.get(c["name"], "unknown")
                    notes.failures.append({"agent": self.name, "tool": c["name"], "server": server, "error": str(e)})
                    result = {"error": "tool_failed_after_retries", "detail": str(e)[:200]}
                else:
                    notes.tool_results.append({"agent": self.name, "tool": c["name"], "args": c["arguments"],
                                               "result": result})
                messages.append({"role": "tool", "tool_call_id": c["id"],
                                 "content": json.dumps(result, ensure_ascii=False, default=str)[:4000]})
        out = final if isinstance(final, dict) else {}
        notes.agent_outputs[self.name] = out
        return out


TRIAGE = SubAgent("triage_agent", prompts.TRIAGE, ["helpdesk_kb"], max_turns=2)
ACCOUNT = SubAgent("account_agent", prompts.ACCOUNT, ["crm_db"], max_turns=2)
POLICY = SubAgent("policy_agent", prompts.POLICY, ["refund_policy"], max_turns=3)
AGENTS = {a.name: a for a in (TRIAGE, ACCOUNT, POLICY)}


class Orchestrator:
    name = "orchestrator"

    def __init__(self, llm: LLM, hub: MCPHub):
        self.llm, self.hub = llm, hub

    # ---------- helpers ----------
    async def delegate(self, to: str, goal: str, inputs: dict, notes: CaseNotes, tracer) -> dict:
        msg = {"from": self.name, "to": to, "goal": goal, "inputs": inputs}
        notes.messages.append(msg)
        tracer.log(self.name, "delegate", None, msg)
        t0 = time.perf_counter()
        out = await AGENTS[to].run(msg, notes, self.llm, self.hub, tracer)
        reply = {"from": to, "to": self.name, "goal": f"result: {goal}", "inputs": out}
        notes.messages.append(reply)
        tracer.log(to, "final", None, reply, "ok", (time.perf_counter() - t0) * 1000)
        return out

    def plan(self, notes: CaseNotes, tracer) -> list[dict]:
        t0 = time.perf_counter()
        steps, status = [], "ok"
        try:
            resp = self.llm.chat([{"role": "system", "content": prompts.ORCHESTRATOR_PLAN},
                                  {"role": "user", "content": json.dumps({"text": notes.text, "as_of": notes.as_of},
                                                                         ensure_ascii=False)}])
            obj = extract_json(resp["content"]) or {}
            steps = [s for s in obj.get("steps", []) if isinstance(s, dict) and s.get("to") in AGENTS]
        except Exception as e:  # noqa: BLE001 - a bad plan must not stop the case
            status = f"fallback: {e}"[:120]
        if not steps or steps[0]["to"] != "triage_agent":
            steps = [{"to": "triage_agent", "goal": "classify the message and find help articles"}] + \
                    [s for s in steps if s["to"] != "triage_agent"]
        tracer.log(self.name, "plan", None, {"steps": steps}, status, (time.perf_counter() - t0) * 1000)
        return steps

    @staticmethod
    def _ids_in_text(ids, text: str) -> list[str]:
        low = text.lower()
        out = []
        for i in ids or []:
            if isinstance(i, str) and i.strip() and re.search(rf"(?<![a-z0-9]){re.escape(i.strip().lower())}(?![a-z0-9])", low):
                out.append(i.strip())
        return out

    # ---------- main flow ----------
    async def handle(self, notes: CaseNotes, tracer) -> dict:
        self.llm.reset()
        self._notes = notes
        steps = self.plan(notes, tracer)
        planned = {s["to"]: s.get("goal", "") for s in steps}

        tri = await self.delegate("triage_agent", planned.get("triage_agent") or "classify the message",
                                  {"text": notes.text, "as_of": notes.as_of}, notes, tracer)
        category = tri.get("category") if tri.get("category") in CATEGORIES else "other"
        order_ids = self._ids_in_text(tri.get("order_ids"), notes.text)
        cust = self._ids_in_text([tri.get("customer_id")], notes.text)
        customer_id = cust[0] if cust else None
        kb_seen = {r2["article_id"] for r in notes.results("kb_search") for r2 in r["result"].get("results", [])}
        kb_ids = [k for k in (tri.get("kb_article_ids") or []) if isinstance(k, str) and k.upper() in kb_seen][:2]
        kb_ids = [k.upper() for k in kb_ids]
        notes.triage = {"category": category, "order_ids": order_ids, "customer_id": customer_id,
                        "items": tri.get("items") or [], "whole_order": bool(tri.get("whole_order")),
                        "language": tri.get("language", "en"), "kb_article_ids": kb_ids}
        if not tri:
            return self.abstain(notes, tracer, "triage step returned no usable result", category)

        # Abstain only for questions outside support topics; a support request without an ID gets a
        # clarifying question instead. With an ID and a known category the case can proceed even if the
        # model thought the message unclear (small models over-ask).
        if tri.get("answerable") is False and not order_ids and not customer_id and category == "other":
            return self.abstain(notes, tracer, tri.get("abstain_reason") or "the answer is not in our records",
                                category)
        if (not order_ids and not customer_id) or (tri.get("clear") is False and category == "other"):
            q = tri.get("clarifying_question") or "Could you share your order ID and tell us what went wrong?"
            return self.finish(notes, tracer, "needs_clarification", category, reply=q)

        # account lookup
        if "account_agent" in planned or order_ids or customer_id:
            await self.delegate("account_agent", planned.get("account_agent") or "look up customer, order and refunds",
                                {"order_ids": order_ids, "customer_id": customer_id}, notes, tracer)
            if self._critical_failure(notes):
                return self.abstain(notes, tracer, self._critical_failure(notes), category)
            found_orders = [r["result"] for r in notes.results("order_get") if "error" not in r["result"]]
            looked_up = {str(r["args"].get("order_id", "")).strip().upper() for r in notes.results("order_get")}
            found_ids = {f["order_id"].upper() for f in found_orders}
            # only an order that was looked up and not found counts as missing
            missing = [o for o in order_ids if o.upper() in looked_up and o.upper() not in found_ids]
            if missing:
                return self.abstain(notes, tracer, f"order {', '.join(missing)} was not found in our records", category)
            if customer_id and any("error" in r["result"] for r in notes.results("customer_get")) and not found_orders:
                return self.abstain(notes, tracer, f"customer {customer_id} was not found in our records", category)
            if category in REFUND_CATEGORIES and not found_orders:
                return self.finish(notes, tracer, "needs_clarification", category,
                                   reply="Which order is this about? Please share the order ID.")

        # policy
        if category in REFUND_CATEGORIES:
            await self.delegate("policy_agent", planned.get("policy_agent") or "check refund eligibility, amount and escalation",
                                {"as_of": notes.as_of, "order_ids": order_ids, "items": notes.triage["items"],
                                 "whole_order": notes.triage["whole_order"]}, notes, tracer)
            if self._critical_failure(notes):
                return self.abstain(notes, tracer, self._critical_failure(notes), category)
            comp = self._last_ok("compute_refund_amount")
            if comp and comp.get("refund_eligible") and not self._last_ok("escalation_check") and self.llm.remaining >= 2:
                await self.delegate("policy_agent", "run escalation_check for this claim",
                                    {"as_of": notes.as_of, "claim_amount_inr": comp.get("refund_amount_inr")},
                                    notes, tracer)
                if self._critical_failure(notes):
                    return self.abstain(notes, tracer, self._critical_failure(notes), category)
            if not comp:
                return self.abstain(notes, tracer, "the refund amount could not be computed", category)

        return self.finish(notes, tracer, "answered", category)

    def _last_ok(self, tool: str, notes: CaseNotes | None = None):
        notes = notes or self._notes
        ok = [r["result"] for r in notes.results(tool) if isinstance(r["result"], dict) and "error" not in r["result"]]
        return ok[-1] if ok else None

    def _critical_failure(self, notes: CaseNotes) -> str | None:
        for f in notes.failures:
            if f["server"] in CRITICAL_SERVERS:
                return f"tool {f['tool']} failed after retries"
        return None

    # ---------- final answer ----------
    def abstain(self, notes, tracer, reason: str, category: str = "other") -> dict:
        reply = f"Sorry, I cannot answer this reliably: {reason}. A support agent will check and get back to you."
        return self.finish(notes, tracer, "abstained", category, reply=reply, reason=reason)

    def finish(self, notes: CaseNotes, tracer, status: str, category: str, reply: str | None = None,
               reason: str | None = None) -> dict:
        self._notes = notes
        elig = comp = esc = None
        if status == "answered":
            comp = self._last_ok("compute_refund_amount")
            esc = self._last_ok("escalation_check")
            elig = self._last_ok("check_refund_eligibility")
        refund_eligible = bool(comp and comp.get("refund_eligible")) and category in REFUND_CATEGORIES
        amount = comp.get("refund_amount_inr") if refund_eligible else None
        escalate = bool(esc and esc.get("escalate")) and refund_eligible
        if escalate:
            priority = "P1"
        elif refund_eligible:
            priority = "P2"
        else:
            priority = "P3"
        kb_ids = notes.triage.get("kb_article_ids", []) if status != "needs_clarification" else []

        citations = list(kb_ids)
        for r in notes.results("order_get"):
            if "error" not in r["result"]:
                citations.append(f"orders:{r['result']['order_id']}")
        if status == "answered":
            if category == "refund_status":
                for r in notes.results("refunds_list"):
                    for x in r["result"].get("refunds", []):
                        if not order_ids_filter(notes) or x["order_id"].upper() in order_ids_filter(notes):
                            citations.append(f"refunds:{x['refund_id']}")
            if escalate:
                citations += [f"refunds:{rid}" for rid in esc.get("recent_refund_ids", [])]
        citations = list(dict.fromkeys(citations))

        if reply is None:
            mode = (elig or {}).get("refund_mode")
            facts = {"language": notes.triage.get("language", "en"), "category": category,
                     "customer_message": notes.text, "refund_eligible": refund_eligible,
                     "refund_amount_inr": amount, "refund_mode": mode, "escalated": escalate,
                     "not_eligible_reasons": [ln["reason"] for ln in (comp or {}).get("lines", []) if not ln["eligible"]],
                     "order_status": [r["result"].get("status") for r in notes.results("order_get") if "error" not in r["result"]],
                     "refunds_found": [x for r in notes.results("refunds_list") for x in r["result"].get("refunds", [])][:5],
                     "help_article_ids": kb_ids}
            reply = self.write_reply(facts)
        words = reply.split()
        if len(words) > 100:
            reply = " ".join(words[:100])
        final_answer = {"category": category, "priority": priority, "refund_eligible": refund_eligible,
                        "refund_amount_inr": amount, "kb_article_ids": kb_ids, "reply_draft": reply}
        out = {"case_id": notes.case_id, "status": status, "final_answer": final_answer, "citations": citations}
        if reason:
            out["reason"] = reason
        tracer.log(self.name, "final", None, {**out, "llm_calls": self.llm.calls}, status)
        return out

    def write_reply(self, facts: dict) -> str:
        try:
            if self.llm.remaining < 1:
                raise BudgetExceeded("no budget left for reply")
            resp = self.llm.chat([{"role": "system", "content": prompts.REPLY},
                                  {"role": "user", "content": json.dumps(facts, ensure_ascii=False, default=str)}])
            text = resp["content"].strip()
            if text:
                return text
        except Exception:  # noqa: BLE001 - fall back to a template reply
            pass
        return template_reply(facts)


def order_ids_filter(notes: CaseNotes) -> set[str]:
    return {o.upper() for o in notes.triage.get("order_ids", [])}


def template_reply(f: dict) -> str:
    if f["escalated"]:
        return (f"Thank you for reporting this. Your refund of Rs {f['refund_amount_inr']} needs a senior agent's "
                "review, and we will update you within 24 hours.")
    if f["refund_eligible"]:
        how = "to your Saathi wallet right away" if f.get("refund_mode") == "instant_wallet" else \
            "to your original payment method in 5 to 7 working days"
        return f"Sorry for the trouble. A refund of Rs {f['refund_amount_inr']} has been approved and will reach you {how}."
    if f["category"] == "late_delivery":
        return "Sorry for the delay. Your order is on its way and you can track it in the app."
    if f["category"] == "refund_status":
        if f["refunds_found"]:
            r = f["refunds_found"][-1]
            return f"Refund {r['refund_id']} of Rs {r['amount_inr']} was created on {r['created_at'][:10]}."
        return "We could not find a refund for this order yet."
    if f["not_eligible_reasons"]:
        return f"Sorry, this item is not eligible for a refund: {f['not_eligible_reasons'][0]}."
    return "Thank you for writing to Saathi Mart. Please see the help article linked for details."
