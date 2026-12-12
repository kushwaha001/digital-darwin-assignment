"""Offline scripted stand-in for an LLM (LLM_MODEL=offline-stub).

It answers through the same chat/tool-call interface as a real model, using keyword rules, so the MCP
servers, hand-offs, retries, traces and eval can be tested without network or GPU. It is a test double:
real results must come from a real model via LLM_BASE_URL / LLM_MODEL.
"""
from __future__ import annotations

import json
import re
import uuid

ITEM_WORDS = ["milk", "paneer", "shampoo", "rice", "mixer", "dahi", "chicken", "tawa", "surmai", "fish", "tea",
              "soap", "kettle", "eggs", "oil", "bread", "atta", "dal", "ghee", "almonds", "tomatoes", "onions"]


def _call(name, args):
    return {"id": f"call_{uuid.uuid4().hex[:8]}", "name": name, "arguments": args}


def _ids(text, prefix):
    return list(dict.fromkeys(re.findall(rf"\b{prefix}\d{{3,}}\b", text, re.I)))


def _category(t: str) -> str:
    t = t.lower()
    if ("refund" in t and any(w in t for w in ["when will", "refund aa gaya", "status", "kab aayega", "already"])):
        return "refund_status"
    if any(w in t for w in ["missing", "received nothing", "nahi mila", "not received"]):
        return "missing_item"
    if any(w in t for w in ["wrong", "galat"]):
        return "wrong_item"
    if any(w in t for w in ["late", "still not here", "not here", "supposed to arrive", "abhi tak"]):
        return "late_delivery"
    if any(w in t for w in ["leak", "kharab", "broken", "torn", "spoil", "smell", "dent", "phata", "crack",
                            "damag", "stopped working", "peeling"]):
        return "damaged_item"
    return "other"


class StubLLM:
    def chat(self, messages, tools=None) -> dict:
        role = messages[0]["content"].split("\n", 1)[0].replace("ROLE:", "").strip()
        user = json.loads(messages[1]["content"]) if messages[1]["content"].startswith("{") else {}
        tool_msgs = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        fn = getattr(self, f"_{role}", None)
        if fn is None:
            return {"content": "{}", "tool_calls": []}
        return fn(user, tool_msgs, len([m for m in messages if m["role"] == "assistant"]))

    @staticmethod
    def _text(user):
        if "text" in user:
            return user["text"]
        return user.get("shared_notes", {}).get("case_text", "")

    def _orchestrator(self, user, tools, turn):
        t = user.get("text", "")
        steps = [{"to": "triage_agent", "goal": "classify and find help articles"}]
        if _ids(t, "O") or _ids(t, "C"):
            steps.append({"to": "account_agent", "goal": "look up order, customer and refunds"})
            if _category(t) in ("damaged_item", "missing_item", "wrong_item"):
                steps.append({"to": "policy_agent", "goal": "check refund rules"})
        return {"content": json.dumps({"steps": steps, "reasoning": "stub plan"}), "tool_calls": []}

    def _triage_agent(self, user, tools, turn):
        t = self._text(user)
        cat = _category(t)
        if turn == 0:
            q = {"damaged_item": "damaged item refund", "missing_item": "missing item", "wrong_item": "wrong item",
                 "late_delivery": "late delivery", "refund_status": "refund status"}.get(cat, t[:60])
            return {"content": "", "tool_calls": [_call("kb_search", {"query": q, "top_k": 3})]}
        kb = [r["article_id"] for tm in tools for r in tm.get("results", [])][:2]
        orders, custs = _ids(t, "O"), _ids(t, "C")
        low = t.lower()
        items = []
        for w in ITEM_WORDS:
            if re.search(rf"\b{w}\b", low):
                qty = 1 if re.search(r"\bone (tray|packet|bottle|unit)\b", low) else None
                items.append({"name": w, "qty": qty})
        answerable = not (cat == "other" and any(w in low for w in ["price", "next week", "should i", "stock"]))
        out = {"category": cat, "priority_hint": "P2" if cat in ("damaged_item", "missing_item", "wrong_item") else "P3",
               "order_ids": orders, "customer_id": custs[0] if custs else None, "items": items,
               "whole_order": any(w in low for w in ["whole order", "received nothing", "poora order"]),
               "clear": bool(orders or custs), "clarifying_question":
                   None if (orders or custs) else "Could you share your order ID and tell us what went wrong?",
               "answerable": answerable, "abstain_reason": None if answerable else "future prices are not in our records",
               "kb_article_ids": kb, "language": "hinglish" if any(w in low for w in ["hai", "mein", "chahiye", "kya", "karo"]) else "en"}
        return {"content": json.dumps(out), "tool_calls": []}

    def _account_agent(self, user, tools, turn):
        inp = user["message"]["inputs"]
        if turn == 0:
            calls = [_call("order_get", {"order_id": o}) for o in inp.get("order_ids", [])]
            if not calls and inp.get("customer_id"):
                calls = [_call("customer_get", {"customer_id": inp["customer_id"]}),
                         _call("refunds_list", {"customer_id": inp["customer_id"]})]
            return {"content": "", "tool_calls": calls}
        cids = list({tm["customer_id"] for tm in tools if "customer_id" in tm and "error" not in tm})
        if turn == 1 and cids:
            calls = [_call("customer_get", {"customer_id": cids[0]}), _call("refunds_list", {"customer_id": cids[0]})]
            return {"content": "", "tool_calls": calls}
        return {"content": json.dumps({"found": bool(cids), "customer_id": cids[0] if cids else None,
                                       "order_ids": inp.get("order_ids", []), "summary": "stub lookup"}),
                "tool_calls": []}

    def _policy_agent(self, user, tools, turn):
        notes = user["shared_notes"]
        inp = user["message"]["inputs"]
        as_of = notes["as_of"]
        orders = [f["result"] for f in notes["facts"] if f["tool"] == "order_get" and "error" not in f["result"]]
        if not orders:
            return {"content": "{}", "tool_calls": []}
        order = orders[0]
        comp = [tm for tm in tools if "lines" in tm]
        prev = [f["result"] for f in notes["facts"] if f["tool"] == "compute_refund_amount"]
        if "claim_amount_inr" in inp and prev:  # re-delegated for escalation only
            if turn == 0:
                return {"content": "", "tool_calls": [_call("escalation_check", {
                    "customer_id": order["customer_id"], "claim_amount_inr": inp["claim_amount_inr"] or 0, "as_of": as_of})]}
            return {"content": "{}", "tool_calls": []}
        if turn == 0:
            if inp.get("whole_order"):
                args = {"order_id": order["order_id"], "as_of": as_of, "whole_order": True}
            else:
                sel = []
                for it in inp.get("items", []):
                    w = it["name"].lower()
                    for line in order["items"]:
                        if w in line["name"].lower() and line["sku"] not in [s["sku"] for s in sel]:
                            sel.append({"sku": line["sku"], "qty": it.get("qty")})
                args = {"order_id": order["order_id"], "as_of": as_of, "items": sel or
                        [{"sku": order["items"][0]["sku"]}]}
            return {"content": "", "tool_calls": [
                _call("check_refund_eligibility", {"order_id": order["order_id"], "as_of": as_of}),
                _call("compute_refund_amount", args)]}
        if turn == 1 and comp:
            amt = comp[-1].get("refund_amount_inr") or 0
            return {"content": "", "tool_calls": [_call("escalation_check", {
                "customer_id": order["customer_id"], "claim_amount_inr": amt, "as_of": as_of})]}
        c = comp[-1] if comp else {}
        return {"content": json.dumps({"refund_eligible": c.get("refund_eligible", False),
                                       "refund_amount_inr": c.get("refund_amount_inr"), "summary": "stub"}),
                "tool_calls": []}

    def _reply_writer(self, user, tools, turn):
        from app.agents import template_reply
        return {"content": template_reply(user), "tool_calls": []}
