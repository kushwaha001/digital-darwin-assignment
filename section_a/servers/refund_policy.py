"""MCP server `refund_policy`: applies Saathi Mart refund rules. All time windows are counted to as_of."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_rules as R  # noqa: E402
from common import connect, parse_as_of, parse_ts, rows  # noqa: E402

from mcp.server.mcpserver import MCPServer  # noqa: E402

server = MCPServer("refund_policy")


def _load(order_id: str):
    with connect() as con:
        o = con.execute("SELECT * FROM orders WHERE upper(order_id)=?", (order_id.strip().upper(),)).fetchone()
        if o is None:
            return None, None, None
        items = rows(con.execute("SELECT * FROM order_items WHERE order_id=?", (o["order_id"],)))
        c = con.execute("SELECT * FROM customers WHERE customer_id=?", (o["customer_id"],)).fetchone()
    return dict(o), items, (dict(c) if c else None)


@server.tool()
def check_refund_eligibility(order_id: str, as_of: str, skus: list[str] | None = None) -> dict:
    """Check which items of an order are inside their refund window at as_of (ISO 8601, IST).
    Perishable: 48 h from delivery; other items: 7 days. Optionally limit to some SKUs.
    Also returns the refund mode (instant_wallet for active Gold members, else original_payment)."""
    t = parse_as_of(as_of)
    order, items, cust = _load(order_id)
    if order is None:
        return {"error": "order_not_found", "order_id": order_id}
    sel = items
    if skus:
        want = {s.strip().lower() for s in skus}
        sel = [i for i in items if i["sku"].lower() in want or any(w in i["name"].lower() for w in want)] or items
    res = [R.item_eligibility(i, parse_ts(order["delivered_at"]), order["status"], t) for i in sel]
    return {"order_id": order["order_id"], "customer_id": order["customer_id"], "status": order["status"],
            "delivered_at": order["delivered_at"], "as_of": t.isoformat(), "items": res,
            "any_eligible": any(r["eligible"] for r in res), "all_eligible": all(r["eligible"] for r in res),
            "refund_mode": R.refund_mode(cust, t), "tier": cust.get("tier") if cust else None,
            "tier_valid_until": cust.get("tier_valid_until") if cust else None}


@server.tool()
def compute_refund_amount(order_id: str, as_of: str, items: list[dict] | None = None,
                          whole_order: bool = False) -> dict:
    """Compute the refund in INR. items is a list like [{"sku": "SKU-MLK-01", "qty": 1}] (name also accepted).
    Set whole_order=true when every item of the order is being refunded. Only items inside their window count.
    The coupon is shared in proportion to line price; the delivery fee is added only for a whole-order refund."""
    t = parse_as_of(as_of)
    order, its, _ = _load(order_id)
    if order is None:
        return {"error": "order_not_found", "order_id": order_id}
    if not items and not whole_order:
        return {"error": "give items or set whole_order=true"}
    return R.compute_amount(order, its, items, whole_order, t)


@server.tool()
def escalation_check(customer_id: str, claim_amount_inr: float, as_of: str) -> dict:
    """Decide if a claim must go to a senior agent: claim above Rs 5,000, or the customer's 4th refund
    in the 30 days before as_of."""
    t = parse_as_of(as_of)
    with connect() as con:
        refs = rows(con.execute("SELECT r.* FROM refunds r JOIN orders o ON o.order_id=r.order_id "
                                "WHERE upper(o.customer_id)=?", (customer_id.strip().upper(),)))
    return {"customer_id": customer_id, **R.escalation(refs, claim_amount_inr, t)}


if __name__ == "__main__":
    server.run("stdio")
