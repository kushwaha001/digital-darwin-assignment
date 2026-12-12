"""Generate the made-up Saathi Mart dataset.

Writes data/saathi.db (SQLite) and data/kb/KB-*.md.
Random background rows use a fixed seed. Customers C0151-C0170 and orders
O1601-O1630 are hand-built scenario rows that the 20 test cases depend on.

Run: python data/generate_data.py
"""
from __future__ import annotations

import random
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
HERE = Path(__file__).resolve().parent
DB = HERE / "saathi.db"
KB = HERE / "kb"

PRODUCTS = [  # sku, name, perishable, price
    ("SKU-MLK-01", "Amul Taaza Milk 500ml", 1, 34), ("SKU-MLK-02", "Gokul Full Cream Milk 1L", 1, 72),
    ("SKU-BRD-01", "Brown Bread 400g", 1, 45), ("SKU-EGG-12", "Farm Eggs (12)", 1, 96),
    ("SKU-PNR-01", "Fresh Paneer 200g", 1, 90), ("SKU-CRD-01", "Dahi 400g", 1, 40),
    ("SKU-TOM-01", "Tomatoes 1kg", 1, 38), ("SKU-ONI-01", "Onions 1kg", 1, 42),
    ("SKU-BAN-01", "Bananas (6)", 1, 48), ("SKU-APL-01", "Shimla Apples 1kg", 1, 180),
    ("SKU-CHK-01", "Chicken Curry Cut 500g", 1, 210), ("SKU-FSH-01", "Surmai Steaks 500g", 1, 420),
    ("SKU-SPN-01", "Palak Bunch", 1, 25), ("SKU-ICE-01", "Vanilla Ice Cream 1L", 1, 199),
    ("SKU-RIC-05", "Basmati Rice 5kg", 0, 649), ("SKU-ATA-05", "Chakki Atta 5kg", 0, 285),
    ("SKU-DAL-01", "Toor Dal 1kg", 0, 165), ("SKU-OIL-01", "Sunflower Oil 1L", 0, 155),
    ("SKU-SUG-01", "Sugar 1kg", 0, 48), ("SKU-TEA-01", "Assam Tea 500g", 0, 260),
    ("SKU-DET-01", "Detergent Powder 1kg", 0, 250), ("SKU-SOP-04", "Bath Soap (4)", 0, 160),
    ("SKU-SHM-01", "Shampoo 340ml", 0, 310), ("SKU-BIS-01", "Marie Biscuits 600g", 0, 90),
    ("SKU-NOD-06", "Instant Noodles (6)", 0, 84), ("SKU-GHE-01", "Cow Ghee 1L", 0, 640),
    ("SKU-DRY-01", "Almonds 500g", 0, 520), ("SKU-PAN-01", "Non-stick Tawa", 0, 899),
    ("SKU-KTL-01", "Electric Kettle", 0, 1299), ("SKU-MIX-01", "Mixer Grinder 750W", 0, 3499),
]
FIRST = ["Aarav", "Vivaan", "Aditya", "Ishaan", "Rohan", "Kabir", "Arjun", "Sai", "Ananya", "Diya",
         "Priya", "Sneha", "Pooja", "Neha", "Kavya", "Meera", "Rahul", "Amit", "Sanjay", "Swati",
         "Nikhil", "Tanvi", "Omkar", "Gauri", "Yash", "Shruti", "Pranav", "Ritika", "Harsh", "Mansi"]
LAST = ["Patil", "Kulkarni", "Deshmukh", "Joshi", "Shinde", "Pawar", "Jadhav", "Gokhale", "Sharma",
        "Verma", "Iyer", "Nair", "Khan", "Singh", "Gupta", "Mehta", "Bhosale", "Chavan", "Rao", "Das"]


def iso(dt: datetime | None) -> str | None:
    return None if dt is None else dt.isoformat(timespec="seconds")


def t(y, m, d, hh=10, mm=0) -> datetime:
    return datetime(y, m, d, hh, mm, tzinfo=IST)


def build_db() -> dict:
    rng = random.Random(42)
    if DB.exists():
        DB.unlink()
    con = sqlite3.connect(DB)
    con.executescript(
        """
        CREATE TABLE customers(customer_id TEXT PRIMARY KEY, name TEXT, tier TEXT, tier_valid_until TEXT);
        CREATE TABLE orders(order_id TEXT PRIMARY KEY, customer_id TEXT, delivered_at TEXT, status TEXT,
                            coupon_inr REAL, delivery_fee_inr REAL);
        CREATE TABLE order_items(order_id TEXT, sku TEXT, name TEXT, perishable INTEGER, qty INTEGER,
                                 unit_price_inr REAL);
        CREATE TABLE refunds(refund_id TEXT PRIMARY KEY, order_id TEXT, amount_inr REAL, created_at TEXT);
        CREATE INDEX ix_orders_c ON orders(customer_id);
        CREATE INDEX ix_items_o ON order_items(order_id);
        CREATE INDEX ix_ref_o ON refunds(order_id);
        """
    )
    customers, orders, items, refunds = [], [], [], []

    # ---------- random background data ----------
    for i in range(1, 151):
        tier = rng.choices(["gold", "silver", "standard"], [0.2, 0.3, 0.5])[0]
        valid = None
        if tier != "standard":
            valid = (t(2026, 6, 1) + timedelta(days=rng.randint(0, 400))).date().isoformat()
        customers.append((f"C{i:04d}", f"{rng.choice(FIRST)} {rng.choice(LAST)}", tier, valid))

    oid = 1001
    for _ in range(600):
        cust = rng.choice(customers)[0]
        status = rng.choices(["delivered", "in_transit", "cancelled"], [0.88, 0.07, 0.05])[0]
        placed = t(2026, 9, 1, 8) + timedelta(minutes=rng.randint(0, 91 * 24 * 60))
        delivered = placed + timedelta(minutes=rng.randint(25, 240)) if status == "delivered" else None
        coupon = rng.choice([0, 0, 0, 25, 50, 75, 100, 150])
        fee = rng.choice([0, 0, 19, 29, 39])
        o = f"O{oid}"
        oid += 1
        for p in rng.sample(PRODUCTS, rng.randint(1, 5)):
            items.append((o, p[0], p[1], p[2], rng.randint(1, 3), float(p[3])))
        orders.append((o, cust, iso(delivered), status, float(coupon), float(fee)))
    rid = 1
    delivered_orders = [o for o in orders if o[3] == "delivered"]
    for o in rng.sample(delivered_orders, 110):
        d = datetime.fromisoformat(o[2]) + timedelta(hours=rng.randint(2, 70))
        refunds.append((f"R{rid:04d}", o[0], float(rng.choice([34, 45, 90, 96, 120, 165, 250, 310, 640])), iso(d)))
        rid += 1

    # ---------- scenario data used by the test cases (as_of mostly 2026-12-01 10:00 IST) ----------
    S = {
        "C0151": ("Neha Kulkarni", "silver", "2027-03-31"),
        "C0152": ("Rohit Pawar", "standard", None),
        "C0153": ("Ayesha Khan", "gold", "2027-01-31"),
        "C0154": ("Vikram Joshi", "standard", None),
        "C0155": ("Sunita Deshmukh", "silver", "2027-02-28"),
        "C0156": ("Karan Mehta", "gold", "2027-06-30"),
        "C0157": ("Farhan Shaikh", "standard", None),
        "C0158": ("Lata Shinde", "silver", "2027-01-15"),
        "C0159": ("Manish Gupta", "standard", None),
        "C0160": ("Ritu Sharma", "gold", "2027-04-30"),
        "C0161": ("Deepak Rao", "gold", "2026-11-20"),   # gold expired before as_of
        "C0162": ("Pallavi Iyer", "standard", None),
        "C0163": ("Imran Sayyed", "silver", "2027-05-31"),
        "C0164": ("Asha Nair", "standard", None),
        "C0165": ("Gaurav Bhosale", "gold", "2027-08-31"),
        "C0166": ("Snehal Chavan", "standard", None),
    }
    for cid, (n, tier, v) in S.items():
        customers.append((cid, n, tier, v))

    def order(o, c, delivered, status, coupon, fee, lines):
        orders.append((o, c, iso(delivered), status, float(coupon), float(fee)))
        for sku, qty in lines:
            p = next(x for x in PRODUCTS if x[0] == sku)
            items.append((o, p[0], p[1], p[2], qty, float(p[3])))

    # T01 damaged perishable within 48h, coupon split
    order("O1601", "C0151", t(2026, 11, 30, 18), "delivered", 50, 30,
          [("SKU-MLK-01", 2), ("SKU-BRD-01", 1), ("SKU-DET-01", 1)])
    # T02 perishable outside 48h
    order("O1602", "C0152", t(2026, 11, 28, 9), "delivered", 0, 29, [("SKU-PNR-01", 2), ("SKU-ATA-05", 1)])
    # T03 wrong non-perishable item, gold valid
    order("O1603", "C0153", t(2026, 11, 27, 12), "delivered", 100, 0,
          [("SKU-SHM-01", 1), ("SKU-OIL-01", 2), ("SKU-TEA-01", 1)])
    # T04 non-perishable outside 7 days
    order("O1604", "C0154", t(2026, 11, 22, 11), "delivered", 0, 19, [("SKU-RIC-05", 1), ("SKU-DAL-01", 2)])
    # T05 whole order missing -> full refund incl. delivery fee
    order("O1605", "C0155", t(2026, 11, 30, 20), "delivered", 40, 39,
          [("SKU-EGG-12", 1), ("SKU-TOM-01", 2), ("SKU-SUG-01", 1)])
    # T06 high value damaged -> escalate
    order("O1606", "C0156", t(2026, 11, 29, 15), "delivered", 0, 0, [("SKU-MIX-01", 2), ("SKU-BIS-01", 1)])
    # T07 4th refund in 30 days -> escalate
    order("O1607", "C0157", t(2026, 11, 30, 19), "delivered", 0, 29, [("SKU-CRD-01", 2), ("SKU-BAN-01", 1)])
    for k, (oo, dd) in enumerate([("O1621", t(2026, 11, 5)), ("O1622", t(2026, 11, 14)), ("O1623", t(2026, 11, 25))]):
        order(oo, "C0157", dd - timedelta(hours=5), "delivered", 0, 29, [("SKU-BRD-01", 1), ("SKU-TOM-01", 1)])
        refunds.append((f"R{9001 + k}", oo, 45.0, iso(dd)))
    # T08 three refunds but one is older than 30 days -> not escalated
    order("O1608", "C0158", t(2026, 11, 30, 21), "delivered", 0, 19, [("SKU-CHK-01", 1), ("SKU-ONI-01", 1)])
    for k, (oo, dd) in enumerate([("O1624", t(2026, 10, 30)), ("O1625", t(2026, 11, 10)), ("O1626", t(2026, 11, 20))]):
        order(oo, "C0158", dd - timedelta(hours=5), "delivered", 0, 19, [("SKU-SPN-01", 2)])
        refunds.append((f"R{9004 + k}", oo, 50.0, iso(dd)))
    # T09 late delivery, still in transit
    order("O1609", "C0159", None, "in_transit", 0, 29, [("SKU-APL-01", 1), ("SKU-NOD-06", 2)])
    # T10 refund status, refund exists
    order("O1610", "C0160", t(2026, 11, 26, 13), "delivered", 0, 0, [("SKU-GHE-01", 1), ("SKU-DRY-01", 1)])
    refunds.append(("R9007", "O1610", 520.0, iso(t(2026, 11, 27, 9, 30))))
    # T15 gold expired, damaged non-perishable within 7 days
    order("O1615", "C0161", t(2026, 11, 28, 17), "delivered", 0, 39, [("SKU-PAN-01", 1), ("SKU-SOP-04", 1)])
    # T16 perishable exactly at 48h
    order("O1616", "C0162", t(2026, 11, 29, 10), "delivered", 0, 19, [("SKU-FSH-01", 1), ("SKU-SUG-01", 1)])
    # T17 wrong items, two lines, coupon split, Hinglish
    order("O1617", "C0163", t(2026, 11, 29, 16), "delivered", 75, 29,
          [("SKU-TEA-01", 1), ("SKU-SOP-04", 1), ("SKU-BIS-01", 2)])
    # T18 refund status, no refunds on record
    order("O1618", "C0164", t(2026, 11, 29, 12), "delivered", 0, 19, [("SKU-OIL-01", 1)])
    # T19 earlier as_of (2026-11-15): kettle delivered 2026-11-10 -> inside 7 days
    order("O1619", "C0165", t(2026, 11, 10, 18), "delivered", 0, 0, [("SKU-KTL-01", 1), ("SKU-TEA-01", 1)])
    # T20 partial quantity damaged, perishable
    order("O1620", "C0166", t(2026, 12, 1, 7), "delivered", 30, 19, [("SKU-EGG-12", 3), ("SKU-MLK-02", 1)])

    con.executemany("INSERT INTO customers VALUES (?,?,?,?)", customers)
    con.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?)", orders)
    con.executemany("INSERT INTO order_items VALUES (?,?,?,?,?,?)", items)
    con.executemany("INSERT INTO refunds VALUES (?,?,?,?)", refunds)
    con.commit()
    con.close()
    return {"customers": len(customers), "orders": len(orders), "order_items": len(items), "refunds": len(refunds)}


KB_ARTICLES = [
    ("Refund window for perishable items",
     "Perishable items (milk, dairy, bread, eggs, fruit, vegetables, meat, fish, frozen food) can be refunded "
     "within 48 hours of delivery. The 48 hours are counted from the delivery time shown on the order to the "
     "time the request is raised. Requests after 48 hours cannot be refunded, but we still record the feedback "
     "for the seller."),
    ("Refund window for non-perishable items",
     "Non-perishable items (rice, atta, dal, oil, packaged food, household and personal care items, kitchen "
     "appliances) can be refunded within 7 days of delivery. The 7 days are counted from the delivery time to "
     "the time the request is raised. After 7 days the item is outside the refund window."),
    ("Damaged or leaking items",
     "If an item arrives damaged, broken or leaking, tell us the order ID and the item name. If the item is "
     "within its refund window, we refund the price you paid for that item after the coupon share is removed. "
     "Please do not throw away the item until the request is closed."),
    ("Missing items in your order",
     "If an item is missing from your bag, share the order ID and the missing item. Missing items follow the "
     "same refund windows: 48 hours for perishable and 7 days for non-perishable items. If every item in the "
     "order is missing, the whole order is refunded, including the delivery fee."),
    ("Wrong item delivered",
     "If you received an item that you did not order, share the order ID and the item you expected. The item "
     "you ordered is refunded within its refund window. You do not need to return low-value wrong items."),
    ("Late delivery",
     "Deliveries can be delayed by traffic, rain or high demand. If your order is still in transit, the rider "
     "is on the way and you can track the order in the app. A late delivery on its own does not make the order "
     "eligible for a refund. If you no longer need an order that has not been dispatched, you can cancel it."),
    ("Refund status and timelines",
     "Once a refund is created, wallet refunds appear instantly and refunds to the original payment method "
     "take 5 to 7 working days. You can see each refund with its refund ID and amount under Orders > Refunds. "
     "If no refund is shown for your order, no refund has been created yet."),
    ("Gold members: instant wallet refunds",
     "Gold members with an active membership (tier valid until on or after the request date) get approved "
     "refunds instantly in their Saathi wallet. If the Gold membership has expired, the refund is processed "
     "like a standard refund to the original payment method."),
    ("How coupon discounts affect refunds",
     "When an order used a coupon, the coupon discount is shared across all items in proportion to their "
     "price. A refund for one item is the item price minus that item's share of the coupon. Example: a "
     "Rs 50 coupon on a Rs 500 order reduces the refund of a Rs 100 item by Rs 10."),
    ("When the delivery fee is refunded",
     "The delivery fee is refunded only when the whole order is refunded. Partial refunds for one or a few "
     "items do not include the delivery fee."),
    ("Escalation of high-value or repeated claims",
     "Claims above Rs 5,000 are reviewed by a senior support agent before payout. A customer's fourth refund "
     "request within 30 days is also reviewed by a senior agent. Escalated claims are answered within 24 hours."),
    ("Cancelling an order",
     "Orders can be cancelled free of charge before dispatch. After dispatch, the order cannot be cancelled, "
     "but you can raise a refund request for eligible items after delivery."),
    ("Payment debited but order failed",
     "If money was debited but the order failed, the amount is reversed automatically by your bank within "
     "5 working days. Share the transaction reference if it has not arrived by then."),
    ("Using your Saathi wallet balance",
     "Wallet balance can be used on any order. Wallet money does not expire and cannot be moved to a bank "
     "account."),
    ("Membership tiers: Gold, Silver and Standard",
     "Saathi Mart has three tiers. Gold members get instant wallet refunds and free delivery above Rs 199. "
     "Silver members get free delivery above Rs 399. Standard members pay the normal delivery fee."),
    ("Delivery slots and service areas in Pune",
     "We deliver across Pune and Pimpri-Chinchwad between 6 AM and 11 PM. Express slots deliver in 30 minutes "
     "in Kothrud, Baner, Aundh, Viman Nagar, Hadapsar and Wakad."),
    ("Contactless delivery",
     "Choose contactless delivery to have the bag left at your door. The rider takes a photo at handover, which "
     "helps us check missing-item claims."),
    ("Photo proof for damage claims",
     "A photo of a damaged item helps us close the request faster. Photos are optional for claims under "
     "Rs 500 and requested for higher-value claims."),
    ("Replacement instead of refund",
     "For damaged or wrong items within the refund window you can ask for a replacement in the next slot "
     "instead of a refund, if the item is in stock."),
    ("Expired or near-expiry products",
     "Products delivered past their expiry date are treated as damaged items and follow the same refund "
     "windows."),
    ("Kharab ya toota hua saaman (Hinglish)",
     "Agar aapka item kharab, toota hua ya leak hua mila hai, toh order ID aur item ka naam bhejiye. Refund "
     "window ke andar ho toh us item ka paisa wapas milega, coupon ka hissa kaat ke. Perishable items ke liye "
     "48 ghante aur baaki items ke liye 7 din ka time hota hai."),
    ("Order late hai? (Hinglish)",
     "Order late hone par rider raaste mein hota hai, app mein tracking dekh sakte hain. Sirf late delivery "
     "ki wajah se refund nahi milta. Dispatch se pehle order cancel kar sakte hain."),
    ("Refund kab aayega? (Hinglish)",
     "Refund ban jaane ke baad wallet refund turant aata hai aur bank ya card refund 5 se 7 working days mein. "
     "Orders > Refunds mein refund ID aur amount dikhta hai. Agar wahan kuch nahi dikh raha, toh abhi tak "
     "refund nahi bana hai."),
    ("Galat item aaya (Hinglish)",
     "Agar aapko galat item mila hai, toh order ID aur jo item aapne order kiya tha woh bataiye. Refund window "
     "ke andar us item ka refund milega. Kam keemat wale galat item wapas karne ki zarurat nahi hai."),
    ("Item missing hai (Hinglish)",
     "Bag mein koi item nahi mila toh order ID aur item ka naam bataiye. Missing item par bhi 48 ghante aur "
     "7 din ka niyam lagta hai. Agar poora order hi nahi mila, toh delivery fee ke saath poora refund hota hai."),
    ("Gold member instant refund (Hinglish)",
     "Gold members jinki membership request ki date tak valid hai, unko approved refund turant Saathi wallet "
     "mein milta hai. Membership expire ho gayi ho toh refund normal tarike se original payment method mein "
     "jaata hai."),
    ("Coupon aur refund (Hinglish)",
     "Coupon ka discount order ke saare items mein unki keemat ke hisaab se baant diya jaata hai. Ek item ke "
     "refund mein us item ka coupon hissa kaat liya jaata hai. Delivery fee sirf poore order ke refund par "
     "wapas milti hai."),
    ("Your data and privacy",
     "Support agents see only your name, tier, orders and refunds. We never ask for your card number, OTP or "
     "UPI PIN in chat."),
    ("Contacting support and response times",
     "Chat support replies within 15 minutes between 7 AM and 11 PM. Escalated claims are answered within "
     "24 hours."),
    ("Frozen and chilled items",
     "Frozen and chilled items such as ice cream, meat and fish are perishable. Report melted or spoiled items "
     "within 48 hours of delivery."),
    ("Festive season and bulk orders",
     "During festivals and for bulk orders above 25 items, delivery slots can move by up to 3 hours. We inform "
     "you in the app when a slot moves."),
    ("48 ghante aur 7 din ka niyam (Hinglish)",
     "Perishable items jaise doodh, paneer, ande, phal, sabzi aur meat ka refund delivery ke 48 ghante ke "
     "andar hi ho sakta hai. Baaki items jaise chawal, atta, tel, sabun aur appliances ka refund 7 din ke andar "
     "ho sakta hai. Time delivery se le kar request ke time tak gina jaata hai."),
]


def build_kb() -> int:
    KB.mkdir(parents=True, exist_ok=True)
    for old in KB.glob("KB-*.md"):
        old.unlink()
    for i, (title, body) in enumerate(KB_ARTICLES, start=1):
        (KB / f"KB-{i:03d}.md").write_text(f"# {title}\n\n{body}\n", encoding="utf-8")
    return len(KB_ARTICLES)


if __name__ == "__main__":
    counts = build_db()
    n_docs = build_kb()
    print(counts, "total rows:", sum(counts.values()), "kb docs:", n_docs)
