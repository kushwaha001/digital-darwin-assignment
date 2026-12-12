"""MCP server `crm_db`: read-only lookups of customers, orders and refunds in the SQLite file at DATA_DB."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import connect, rows  # noqa: E402

from mcp.server.mcpserver import MCPServer  # noqa: E402

server = MCPServer("crm_db")


def _norm(x: str) -> str:
    return str(x).strip().upper()


@server.tool()
def customer_get(customer_id: str) -> dict:
    """Get one customer: customer_id, name, tier (gold/silver/standard) and tier_valid_until."""
    with connect() as con:
        r = con.execute("SELECT * FROM customers WHERE upper(customer_id)=?", (_norm(customer_id),)).fetchone()
    if r is None:
        return {"error": "not_found", "customer_id": customer_id}
    return dict(r)


@server.tool()
def orders_list(customer_id: str, limit: int = 10) -> dict:
    """List a customer's most recent orders (newest first) without their items."""
    limit = max(1, min(int(limit), 50))
    with connect() as con:
        found = con.execute("SELECT 1 FROM customers WHERE upper(customer_id)=?", (_norm(customer_id),)).fetchone()
        cur = con.execute(
            "SELECT * FROM orders WHERE upper(customer_id)=? ORDER BY coalesce(delivered_at,'9999') DESC LIMIT ?",
            (_norm(customer_id), limit))
        out = rows(cur)
    if found is None:
        return {"error": "customer_not_found", "customer_id": customer_id}
    return {"customer_id": customer_id, "orders": out}


@server.tool()
def order_get(order_id: str) -> dict:
    """Get one order with its line items (sku, name, perishable, qty, unit_price_inr), coupon and delivery fee."""
    with connect() as con:
        o = con.execute("SELECT * FROM orders WHERE upper(order_id)=?", (_norm(order_id),)).fetchone()
        if o is None:
            return {"error": "not_found", "order_id": order_id}
        items = rows(con.execute("SELECT sku, name, perishable, qty, unit_price_inr FROM order_items "
                                 "WHERE order_id=?", (o["order_id"],)))
    d = dict(o)
    d["items"] = items
    return d


@server.tool()
def refunds_list(customer_id: str | None = None, order_id: str | None = None) -> dict:
    """List refunds for an order, or for all orders of a customer. Give order_id or customer_id."""
    if not customer_id and not order_id:
        return {"error": "need customer_id or order_id"}
    with connect() as con:
        if order_id:
            cur = con.execute("SELECT * FROM refunds WHERE upper(order_id)=? ORDER BY created_at",
                              (_norm(order_id),))
        else:
            cur = con.execute("SELECT r.* FROM refunds r JOIN orders o ON o.order_id=r.order_id "
                              "WHERE upper(o.customer_id)=? ORDER BY r.created_at", (_norm(customer_id),))
        out = rows(cur)
    return {"customer_id": customer_id, "order_id": order_id, "refunds": out}


if __name__ == "__main__":
    server.run("stdio")
