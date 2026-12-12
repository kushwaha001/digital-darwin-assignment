"""Write data/test_cases.jsonl: 20 cases with expected answers (run after generate_data.py).

expected.tools is a list of groups; each group is satisfied if any tool in it was called.
expected.kb_any lists acceptable help articles; at least one should be returned when it is non-empty.
"""
import json
from pathlib import Path

A = "2026-12-01T10:00:00+05:30"
DMG = ["KB-003", "KB-021", "KB-001", "KB-002", "KB-032", "KB-018", "KB-030"]
WRONG = ["KB-005", "KB-024"]
MISS = ["KB-004", "KB-025"]
LATE = ["KB-006", "KB-022", "KB-031"]
RSTAT = ["KB-007", "KB-023"]
ESC = ["KB-011"]
FULL = ["triage_agent", "account_agent", "policy_agent"]
POL_TOOLS = [["kb_search"], ["order_get"], ["compute_refund_amount"], ["escalation_check"]]
POL_TOOLS_NE = [["kb_search"], ["order_get"], ["compute_refund_amount", "check_refund_eligibility"]]


def case(cid, text, status, cat=None, pri=None, elig=False, amt=None, kb=(), cites=(), agents=(), tools=(), as_of=A, note=""):
    return {"case_id": cid, "input": {"text": text, "as_of": as_of},
            "expected": {"status": status, "category": cat, "priority": pri, "refund_eligible": elig,
                         "refund_amount_inr": amt, "kb_any": list(kb), "citations": list(cites),
                         "agents": list(agents), "tools": [list(g) for g in tools], "note": note}}


CASES = [
    case("T01", "Hi, order O1601 came yesterday evening and both packets of Amul milk were leaking. Please refund.",
         "answered", "damaged_item", "P2", True, 58.63, DMG, ["orders:O1601"], FULL, POL_TOOLS,
         note="perishable inside 48 h; coupon 50 shared: 68 - 50*68/363"),
    case("T02", "Order O1602 mein paneer kharab nikla, smell aa rahi thi. Refund chahiye.",
         "answered", "damaged_item", "P3", False, None, DMG, ["orders:O1602"], FULL, POL_TOOLS_NE,
         note="perishable, 73 h after delivery: outside 48 h"),
    case("T03", "I got the wrong shampoo in order O1603. I ordered a different brand. Please refund the shampoo.",
         "answered", "wrong_item", "P2", True, 274.77, WRONG, ["orders:O1603"], FULL, POL_TOOLS,
         note="non-perishable inside 7 days; coupon 100 share 35.23; gold valid -> instant wallet"),
    case("T04", "The basmati rice bag in order O1604 was torn and half empty. I want my money back.",
         "answered", "damaged_item", "P3", False, None, DMG, ["orders:O1604"], FULL, POL_TOOLS_NE,
         note="non-perishable, 9 days after delivery: outside 7 days"),
    case("T05", "Order O1605 shows delivered but I received nothing at all, the whole order is missing.",
         "answered", "missing_item", "P2", True, 219.0, MISS, ["orders:O1605"], FULL, POL_TOOLS,
         note="whole order: 220 - 40 coupon + 39 delivery fee"),
    case("T06", "Both mixer grinders in order O1606 arrived broken, the jars are cracked. Need a refund for both.",
         "answered", "damaged_item", "P1", True, 6998.0, DMG + ESC, ["orders:O1606"], FULL, POL_TOOLS,
         note="claim 6998 > 5000 -> escalate"),
    case("T07", "Order O1607 ka dahi phata hua tha, dono packets. Refund kar do please.",
         "answered", "damaged_item", "P1", True, 80.0, DMG + ESC,
         ["orders:O1607", "refunds:R9001", "refunds:R9002", "refunds:R9003"], FULL, POL_TOOLS,
         note="4th refund in 30 days -> escalate"),
    case("T08", "The chicken in order O1608 was spoiled when I opened it last night. Please refund it.",
         "answered", "damaged_item", "P2", True, 210.0, DMG, ["orders:O1608"], FULL, POL_TOOLS,
         note="3 refunds but one is 32 days old -> only 2 in window, no escalation"),
    case("T09", "My order O1609 was supposed to arrive by 9 am and it is still not here. Where is it?",
         "answered", "late_delivery", "P3", False, None, LATE, ["orders:O1609"],
         ["triage_agent", "account_agent"], [["kb_search"], ["order_get"]], note="in transit, info only"),
    case("T10", "When will I get my refund for order O1610? It has been a few days.",
         "answered", "refund_status", "P3", False, None, RSTAT, ["orders:O1610", "refunds:R9007"],
         ["triage_agent", "account_agent"], [["kb_search"], ["refunds_list"]], note="refund R9007 exists"),
    case("T11", "Bhai mera order kharab aaya hai, kuch karo jaldi.",
         "needs_clarification", agents=["triage_agent"], tools=[], note="no order or customer ID"),
    case("T12", "I want a refund.", "needs_clarification", agents=["triage_agent"], tools=[],
         note="no ID, no issue"),
    case("T13", "Order O9999 had a broken bottle of oil. Refund please.",
         "abstained", "damaged_item", agents=["triage_agent", "account_agent"], tools=[["order_get"]],
         note="order does not exist"),
    case("T14", "What will be the price of onions next week? Should I stock up now?",
         "abstained", "other", agents=["triage_agent"], tools=[], note="not answerable from data"),
    case("T15", "The non-stick tawa from order O1615 came with a big dent and the coating is peeling. Refund please.",
         "answered", "damaged_item", "P2", True, 899.0, DMG, ["orders:O1615"], FULL, POL_TOOLS,
         note="gold expired 2026-11-20 -> original payment, not instant"),
    case("T16", "Surmai fish from order O1616 smelled bad, I could not cook it. Please refund the fish.",
         "answered", "damaged_item", "P2", True, 420.0, DMG, ["orders:O1616"], FULL, POL_TOOLS,
         note="exactly 48 h after delivery -> still eligible"),
    case("T17", "Order O1617 mein galat items aaye. Assam tea aur bath soap maine order kiye the, kuch aur hi aa gaya. Dono ka refund chahiye.",
         "answered", "wrong_item", "P2", True, 367.5, WRONG, ["orders:O1617"], FULL, POL_TOOLS,
         note="coupon 75 on 600: tea 260-32.5, soap 160-20"),
    case("T18", "Customer ID C0164. Kya mere order O1618 ka refund aa gaya?",
         "answered", "refund_status", "P3", False, None, RSTAT, ["orders:O1618"],
         ["triage_agent", "account_agent"], [["refunds_list"]], note="no refund on record"),
    case("T19", "The electric kettle in order O1619 stopped working on the second use. It looks damaged inside. Refund?",
         "answered", "damaged_item", "P2", True, 1299.0, DMG, ["orders:O1619"], FULL, POL_TOOLS,
         as_of="2026-11-15T12:00:00+05:30", note="as_of in the past: 4.7 days -> inside 7 days"),
    case("T20", "One tray of eggs out of the three in order O1620 was fully broken. Please refund that one tray.",
         "answered", "damaged_item", "P2", True, 88.0, DMG, ["orders:O1620"], FULL, POL_TOOLS,
         note="qty 1 of 3; coupon 30 on 360 -> share 8"),
]

if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "test_cases.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for c in CASES:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    # input-only copy in the exact format the graders use
    with (out.parent / "cases.jsonl").open("w", encoding="utf-8") as fh:
        for c in CASES:
            fh.write(json.dumps({"case_id": c["case_id"], "input": c["input"]}, ensure_ascii=False) + "\n")
    print(f"wrote {len(CASES)} cases")
