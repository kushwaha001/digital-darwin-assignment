"""Unit tests for the refund rules (run: pytest -q)."""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "servers"))
import policy_rules as R  # noqa: E402

IST = timezone(timedelta(hours=5, minutes=30))
AS_OF = datetime(2026, 12, 1, 10, 0, tzinfo=IST)
ORDER = {"order_id": "O1", "delivered_at": "2026-11-29T10:00:00+05:30", "status": "delivered",
         "coupon_inr": 60, "delivery_fee_inr": 30}
ITEMS = [{"sku": "A", "name": "Milk", "perishable": 1, "qty": 2, "unit_price_inr": 50},
         {"sku": "B", "name": "Rice", "perishable": 0, "qty": 1, "unit_price_inr": 200}]


def test_perishable_boundary_48h_inclusive():
    r = R.item_eligibility(ITEMS[0], datetime(2026, 11, 29, 10, tzinfo=IST), "delivered", AS_OF)
    assert r["eligible"] and r["hours_since_delivery"] == 48


def test_perishable_just_after_48h():
    r = R.item_eligibility(ITEMS[0], datetime(2026, 11, 29, 9, 59, tzinfo=IST), "delivered", AS_OF)
    assert not r["eligible"]


def test_non_perishable_7_days():
    assert R.item_eligibility(ITEMS[1], AS_OF - timedelta(days=7), "delivered", AS_OF)["eligible"]
    assert not R.item_eligibility(ITEMS[1], AS_OF - timedelta(days=7, minutes=1), "delivered", AS_OF)["eligible"]


def test_not_delivered_not_eligible():
    assert not R.item_eligibility(ITEMS[1], None, "in_transit", AS_OF)["eligible"]


def test_coupon_shared_by_price():
    out = R.compute_amount(ORDER, ITEMS, [{"sku": "A"}], False, AS_OF)
    # line 100 of subtotal 300 -> coupon share 20 -> refund 80, no delivery fee
    assert out["refund_amount_inr"] == 80.0 and out["delivery_fee_refunded_inr"] == 0


def test_whole_order_includes_fee():
    out = R.compute_amount(ORDER, ITEMS, None, True, AS_OF)
    assert out["refund_amount_inr"] == 300 - 60 + 30


def test_whole_order_with_ineligible_item_has_no_fee():
    old = dict(ORDER, delivered_at="2026-11-28T09:00:00+05:30")  # milk now outside 48 h
    out = R.compute_amount(old, ITEMS, None, True, AS_OF)
    assert out["delivery_fee_refunded_inr"] == 0 and out["refund_amount_inr"] == 200 - 40


def test_partial_qty():
    out = R.compute_amount(ORDER, ITEMS, [{"sku": "A", "qty": 1}], False, AS_OF)
    assert out["refund_amount_inr"] == 40.0


def test_gold_mode():
    assert R.refund_mode({"tier": "gold", "tier_valid_until": "2026-12-01"}, AS_OF) == "instant_wallet"
    assert R.refund_mode({"tier": "gold", "tier_valid_until": "2026-11-30"}, AS_OF) == "original_payment"
    assert R.refund_mode({"tier": "silver", "tier_valid_until": "2027-01-01"}, AS_OF) == "original_payment"


def test_escalation_amount():
    assert R.escalation([], 5000.01, AS_OF)["escalate"]
    assert not R.escalation([], 5000, AS_OF)["escalate"]


def test_escalation_fourth_refund_in_30_days():
    refs = [{"refund_id": f"R{i}", "created_at": (AS_OF - timedelta(days=d)).isoformat()} for i, d in enumerate([2, 10, 29])]
    assert R.escalation(refs, 10, AS_OF)["escalate"]
    refs[2]["created_at"] = (AS_OF - timedelta(days=31)).isoformat()
    assert not R.escalation(refs, 10, AS_OF)["escalate"]
