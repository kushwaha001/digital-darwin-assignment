"""Pure refund rules used by the refund_policy MCP server. Kept separate so they can be unit tested.

Rules (from the brief):
- Perishable items: refundable within 48 h of delivered_at; other items within 7 days. Counted to as_of.
- The coupon is shared across items in proportion to line price (unit_price * qty).
- The delivery fee is refunded only when the whole order is refunded.
- Gold members with tier_valid_until on or after as_of get an instant wallet refund.
- A claim above Rs 5,000, or a customer's 4th refund in the 30 days before as_of, must be escalated.
"""
from __future__ import annotations

from datetime import datetime, timedelta

from common import parse_date_end, parse_ts

PERISHABLE_HOURS = 48
NON_PERISHABLE_HOURS = 7 * 24
ESCALATION_AMOUNT = 5000
REPEAT_WINDOW_DAYS = 30
REPEAT_LIMIT = 3  # the 4th refund in the window escalates


def item_eligibility(item: dict, delivered_at: datetime | None, status: str, as_of: datetime) -> dict:
    window = PERISHABLE_HOURS if int(item["perishable"]) == 1 else NON_PERISHABLE_HOURS
    out = {"sku": item["sku"], "name": item["name"], "perishable": int(item["perishable"]),
           "window_hours": window}
    if status != "delivered" or delivered_at is None:
        out.update(eligible=False, reason=f"order status is {status}; refund window starts only after delivery",
                   hours_since_delivery=None)
        return out
    hours = (as_of - delivered_at).total_seconds() / 3600
    out["hours_since_delivery"] = round(hours, 2)
    if hours < 0:
        out.update(eligible=False, reason="as_of is before delivery")
    elif hours <= window:
        out.update(eligible=True, reason=f"within {window} h window")
    else:
        out.update(eligible=False, reason=f"outside {window} h window")
    return out


def refund_mode(customer: dict | None, as_of: datetime) -> str:
    if customer and customer.get("tier") == "gold":
        valid = parse_date_end(customer.get("tier_valid_until"))
        if valid is not None and valid >= as_of:
            return "instant_wallet"
    return "original_payment"


def select_items(items: list[dict], requested: list[dict] | None) -> tuple[list[dict], list[str]]:
    """Match requested lines (by sku or by part of the name) to order items. Returns lines with qty and unknowns."""
    if not requested:
        return [dict(i) for i in items], []
    chosen, unknown = [], []
    for req in requested:
        key = str(req.get("sku") or req.get("name") or "").strip().lower()
        match = next((i for i in items if i["sku"].lower() == key), None)
        if match is None and key:
            match = next((i for i in items if key in i["name"].lower() or i["name"].lower() in key), None)
        if match is None:
            unknown.append(key)
            continue
        qty = req.get("qty")
        qty = match["qty"] if qty in (None, "", 0) else max(1, min(int(qty), int(match["qty"])))
        line = dict(match)
        line["qty"] = qty
        chosen.append(line)
    return chosen, unknown


def compute_amount(order: dict, items: list[dict], requested: list[dict] | None, whole_order: bool,
                   as_of: datetime) -> dict:
    delivered = parse_ts(order.get("delivered_at"))
    status = order.get("status", "")
    subtotal = sum(float(i["unit_price_inr"]) * int(i["qty"]) for i in items)
    coupon = float(order.get("coupon_inr") or 0)
    fee = float(order.get("delivery_fee_inr") or 0)
    lines, unknown = select_items(items, None if whole_order else requested)
    out_lines, total = [], 0.0
    for ln in lines:
        el = item_eligibility(ln, delivered, status, as_of)
        gross = float(ln["unit_price_inr"]) * int(ln["qty"])
        share = coupon * gross / subtotal if subtotal > 0 else 0.0
        net = round(gross - share, 2) if el["eligible"] else 0.0
        total += net
        out_lines.append({"sku": ln["sku"], "name": ln["name"], "qty": int(ln["qty"]), "gross_inr": round(gross, 2),
                          "coupon_share_inr": round(share, 2), "eligible": el["eligible"], "reason": el["reason"],
                          "refund_inr": net})
    whole = bool(whole_order) or (
        len(lines) == len(items) and all(int(a["qty"]) == int(b["qty"]) for a, b in zip(
            sorted(lines, key=lambda x: x["sku"]), sorted(items, key=lambda x: x["sku"]))))
    all_ok = bool(out_lines) and all(x["eligible"] for x in out_lines)
    fee_refunded = whole and all_ok and fee > 0
    if fee_refunded:
        total += fee
    total = round(total, 2)
    return {"order_id": order["order_id"], "lines": out_lines, "unknown_items": unknown,
            "whole_order_refund": whole and all_ok, "delivery_fee_refunded_inr": fee if fee_refunded else 0.0,
            "refund_amount_inr": total if total > 0 else None, "refund_eligible": total > 0}


def escalation(refunds: list[dict], claim_amount: float, as_of: datetime) -> dict:
    start = as_of - timedelta(days=REPEAT_WINDOW_DAYS)
    recent = [r for r in refunds if (ts := parse_ts(r.get("created_at"))) is not None and start <= ts < as_of]
    high = float(claim_amount or 0) > ESCALATION_AMOUNT
    repeat = len(recent) >= REPEAT_LIMIT
    reasons = []
    if high:
        reasons.append(f"claim Rs {claim_amount} is above Rs {ESCALATION_AMOUNT}")
    if repeat:
        reasons.append(f"this would be refund number {len(recent) + 1} in the 30 days before as_of")
    return {"escalate": high or repeat, "reasons": reasons, "refunds_in_last_30_days": len(recent),
            "recent_refund_ids": [r["refund_id"] for r in recent], "claim_amount_inr": claim_amount}
