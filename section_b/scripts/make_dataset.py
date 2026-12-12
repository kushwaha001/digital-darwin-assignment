"""Build the synthetic Hinglish order-complaint extraction dataset.

No LLM is used: messages are composed from hand-written English and Hinglish sentence templates with
random slots (order ID formats, products, cities, money formats) and distractor numbers (quantities,
times, dates) that must not be read as amounts. Labels are set by the generator, so every label is known
to be correct by construction; scripts/check_dataset.py then checks them against the text.

Output: data/train.jsonl (1,600), data/val.jsonl (200), data/test.jsonl (200).
The test split also uses parts the model never sees in training: the last issue sentence of every
intent (in both languages), 8 products and 5 cities. Half of the test draws come from these held-out parts.
Run: python scripts/make_dataset.py
"""
from __future__ import annotations

import json
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data"
INTENTS = ["late_delivery", "missing_item", "damaged_item", "wrong_item", "refund_status", "payment_issue",
           "cancel_order", "other"]

PRODUCTS = ["Amul butter 500g", "Aashirvaad atta 10kg", "Tata salt", "Fortune sunflower oil 1L", "Maggi noodles pack",
            "Parle-G biscuits", "Britannia bread", "paneer 200g", "toned milk 1L", "eggs tray", "basmati rice 5kg",
            "toor dal 1kg", "Surf Excel 1kg", "Dettol handwash", "Colgate toothpaste", "Lays chips", "Haldiram bhujia",
            "Cadbury Dairy Milk", "Nescafe coffee 100g", "Red Label tea 500g", "mango pickle", "ghee 1L", "curd 400g",
            "ice cream tub", "chicken 1kg", "mutton 500g", "fish fillet", "tomatoes 2kg", "onions 5kg", "potatoes 3kg",
            "bananas", "apples 1kg", "watermelon", "coriander bunch", "Kissan jam", "Horlicks 500g", "baby diapers",
            "Himalaya face wash", "LED bulb", "mixer grinder", "pressure cooker 5L", "steel water bottle",
            "birthday cake", "Real juice 1L", "Coca-Cola 2L", "oats 1kg", "almonds 250g", "cashews 500g",
            "dishwash gel", "phenyl 1L", "atta noodles", "frozen peas", "corn flakes", "peanut butter"]
CITIES = ["Pune", "Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai", "Kolkata", "Ahmedabad", "Jaipur",
          "Lucknow", "Indore", "Bhopal", "Nagpur", "Surat", "Vadodara", "Noida", "Gurgaon", "Chandigarh",
          "Kochi", "Patna", "Varanasi", "Nashik", "Thane", "Coimbatore", "Visakhapatnam", "Ranchi", "Dehradun"]


def order_id(r: random.Random) -> str:
    k = r.randint(0, 5)
    if k == 0:
        return f"OD{r.randint(10000, 99999)}"
    if k == 1:
        return f"ORD-{r.randint(2025, 2026)}-{r.randint(1000, 99999)}"
    if k == 2:
        return f"SM{r.randint(100000, 9999999)}"
    if k == 3:
        return f"{r.randint(1000000, 9999999)}"
    if k == 4:
        return f"O{r.randint(1000, 99999)}"
    return f"{r.choice(['BB', 'ZP', 'GR'])}{r.randint(10, 99)}{r.choice('ABCDEFGHJK')}{r.randint(1000, 9999)}"


def amount(r: random.Random) -> tuple[str, float]:
    if r.random() < 0.15:
        v = round(r.randint(20, 1500) + r.choice([0.5, 0.25, 0.75, 0.0]), 2)
    else:
        v = float(r.choice([r.randint(20, 999), r.randint(1000, 6000), r.randrange(50, 3000, 50)]))
    whole = int(v) == v
    num = f"{int(v)}" if whole else f"{v:.2f}"
    comma = f"{int(v):,}" if whole else f"{v:,.2f}"
    fmt = r.choice([f"Rs {num}", f"Rs. {num}", f"₹{comma}", f"₹ {num}", f"INR {num}", f"{num} rupees", f"{comma} rs",
                    f"Rs {comma}", f"{num} rs"])
    return fmt, (int(v) if whole else v)


def ordinal(d: int) -> str:
    return f"{d}th" if 11 <= d % 100 <= 13 else f"{d}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(d % 10, 'th')}"


def distractors(r: random.Random, hing: bool, k: int) -> list[str]:
    n = r.randint(2, 6)
    h = r.randint(7, 9)
    e = r.randint(4, 7)
    en = [f"I had ordered {n} packets.", r.choice([f"The slot was {h} to {h + 2} am.", f"I picked the {e} to {e + 2} pm slot."]),
          f"It was placed on the {ordinal(r.randint(2, 28))}.", f"I have been a customer for {n} years.",
          f"My building has {r.randint(4, 20)} floors and the lift was working.",
          f"The app showed {r.randint(10, 45)} minutes as ETA.", f"I called {n} times already.",
          f"We are {n} people at home."]
    hi = [f"Maine {n} packet mangwaye the.", r.choice([f"Slot subah {h} se {h + 2} baje ka tha.", f"Shaam {e} se {e + 2} ka slot liya tha."]),
          f"Order {r.randint(2, 28)} tareekh ko kiya tha.", f"Main {n} saal se aapka customer hoon.",
          f"App pe {r.randint(10, 45)} minute dikha raha tha.", f"Maine {n} baar call kiya.",
          f"Ghar pe hum {n} log hain."]
    return r.sample(hi if hing else en, k)


# ---- intent sentences. {p}=product, {a}=amount text. Lists of (english, hinglish) templates ----
ISSUE = {
    "late_delivery": (
        ["My order still has not arrived and it is way past the promised time.",
         "The delivery was supposed to come in 30 minutes but it has been more than two hours.",
         "The {p} I ordered for the evening has still not been delivered.",
         "The rider has been stuck at the same spot on the map for an hour.",
         "Delivery is very late today, the {p} was needed for a party."],
        ["Mera order abhi tak nahi aaya, time kab ka nikal gaya.",
         "30 minute bola tha par 2 ghante ho gaye, delivery nahi hui.",
         "{p} shaam ke liye mangaya tha, abhi tak nahi pahuncha.",
         "Rider ek ghante se ek hi jagah ruka hua hai map pe.",
         "Aaj delivery bahut late hai, {p} party ke liye chahiye tha."]),
    "missing_item": (
        ["The {p} was missing from the bag when it was delivered.",
         "I got the bag but the {p} was not inside even though the bill shows it.",
         "One item is missing, the {p} never came.",
         "Everything came except the {p}.",
         "The invoice lists {p} but it was not in my delivery."],
        ["Bag mein {p} tha hi nahi.",
         "Bill mein {p} hai par packet mein nahi mila.",
         "Ek item missing hai, {p} aaya hi nahi.",
         "Sab aa gaya bas {p} nahi aaya.",
         "{p} ka paisa liya par item diya hi nahi."]),
    "damaged_item": (
        ["The {p} arrived damaged and the packet was torn.",
         "The {p} was leaking all over the other items.",
         "The {p} came broken, I cannot use it.",
         "The {p} was spoiled and smelled bad when I opened it.",
         "The box of {p} was crushed and the product inside is damaged."],
        ["{p} toota hua aaya, packet phata hua tha.",
         "{p} leak ho raha tha, baaki saaman bhi kharab ho gaya.",
         "{p} kharab nikla, use nahi kar sakte.",
         "{p} sada hua tha, kholte hi smell aa rahi thi.",
         "{p} ka dabba pichka hua tha aur andar se damage hai."]),
    "wrong_item": (
        ["I ordered {p} but received something completely different.",
         "You sent me the wrong product instead of {p}.",
         "The bag had another brand instead of the {p} I ordered.",
         "I got the wrong size, I had ordered {p}.",
         "Instead of {p} someone else's item came in my order."],
        ["Maine {p} order kiya tha par kuch aur hi aa gaya.",
         "{p} ki jagah galat item bhej diya.",
         "{p} mangaya tha, dusra brand aa gaya.",
         "Galat size aaya, maine {p} order kiya tha.",
         "{p} ki jagah kisi aur ka saaman aa gaya mere order mein."]),
    "refund_status": (
        ["I was told my refund of {a} was approved but I have not received it yet.",
         "What is the status of my refund? It has been a week.",
         "The refund for the {p} still has not reached my account.",
         "Can you check when my refund of {a} will be credited?",
         "My refund shows processed but my bank has not got it."],
        ["Mera refund {a} approve hua tha par abhi tak nahi aaya.",
         "Refund ka status kya hai? Ek hafta ho gaya.",
         "{p} ka refund abhi tak account mein nahi aaya.",
         "{a} ka refund kab tak aayega, check karo please.",
         "Refund processed dikha raha hai par bank mein nahi aaya."]),
    "payment_issue": (
        ["My payment of {a} was deducted but the order failed.",
         "I was charged twice for the same order, {a} each time.",
         "UPI payment went through but the app says payment pending.",
         "The card was charged {a} but no order was created.",
         "Money got debited but the checkout page crashed."],
        ["Mera {a} kat gaya par order fail ho gaya.",
         "Ek hi order ke liye do baar paisa kata, {a} dono baar.",
         "UPI se payment ho gaya par app pe pending dikha raha hai.",
         "Card se {a} kat gaye par order bana hi nahi.",
         "Paisa debit ho gaya par checkout page crash ho gaya."]),
    "cancel_order": (
        ["Please cancel my order, I placed it by mistake.",
         "I want to cancel the {p} order, I do not need it anymore.",
         "Kindly cancel this order before it is dispatched.",
         "I need to cancel because I will not be home today.",
         "Cancel the order please, I ordered the {p} twice by mistake."],
        ["Please mera order cancel kar do, galti se ho gaya.",
         "{p} wala order cancel karna hai, ab nahi chahiye.",
         "Dispatch hone se pehle order cancel kar dijiye.",
         "Aaj ghar pe nahi hoon, order cancel karna hai.",
         "Order cancel karo please, {p} do baar order ho gaya galti se."]),
    "other": (
        ["How can I change the delivery address for future orders?",
         "I need a GST invoice for my purchase.",
         "Can you tell me if you deliver to my new society?",
         "How do I apply a coupon code on the app?",
         "I want to update my phone number in the account."],
        ["Delivery address kaise change karun aage ke orders ke liye?",
         "Mujhe GST bill chahiye apni purchase ka.",
         "Kya aap meri nayi society mein deliver karte ho?",
         "App pe coupon code kaise lagaun?",
         "Account mein phone number update karna hai."]),
}
REQUEST = {
    "late_delivery": (["Please tell me when it will reach.", "Please share an updated time.", "Kindly expedite it."],
                      ["Kab tak aayega bata do.", "Jaldi bhejo please.", "Updated time batao."]),
    "missing_item": (["Please send it or refund me.", "Kindly arrange the missing item.", "Please look into this."],
                     ["Item bhejo ya refund karo.", "Missing item jaldi bhejo.", "Isko dekh lo please."]),
    "damaged_item": (["Please replace it or refund.", "I want a replacement.", "Please arrange a refund."],
                     ["Replace karo ya refund do.", "Replacement chahiye.", "Refund kar do please."]),
    "wrong_item": (["Please send the right one.", "Kindly arrange a pickup and send the correct item.", "Please fix this."],
                   ["Sahi item bhejo.", "Pickup karwa ke sahi item bhejo.", "Isko theek karo."]),
    "refund_status": (["Please share the reference number.", "Kindly update me.", "When will it be credited?"],
                      ["Reference number bhejo.", "Update do please.", "Kab credit hoga?"]),
    "payment_issue": (["Please reverse the amount.", "Kindly check with the payment team.", "Please help."],
                      ["Paisa wapas karo.", "Payment team se check karo.", "Help karo please."]),
    "cancel_order": (["Confirm once it is cancelled.", "Please process the cancellation.", "Thanks in advance."],
                     ["Cancel hone pe confirm karna.", "Cancellation process karo.", "Pehle se thanks."]),
    "other": (["Please guide me.", "Let me know the steps.", "Thanks."],
              ["Guide kar do.", "Steps bata do.", "Thanks."]),
}
TONE = {
    "negative": (["This is really frustrating.", "Very disappointed with the service.", "This keeps happening and it is unacceptable.",
                  "Worst experience so far.", "I am quite upset about this."],
                 ["Bahut bekaar service hai.", "Kaafi disappointed hoon.", "Har baar yahi hota hai, ye theek nahi hai.",
                  "Bilkul faltu experience.", "Bahut gussa aa raha hai."]),
    "neutral": (["Just wanted to report this.", "Please check.", "Sharing the details below.", "Writing about my recent order."],
                ["Bas bata raha hoon.", "Check kar lena.", "Details neeche hai.", "Recent order ke baare mein likh raha hoon."]),
    "positive": (["I usually love your service, so just letting you know.", "Thanks for the quick help last time!",
                  "Great app overall, really happy with it.", "Your team has always been helpful, thank you."],
                 ["Aapki service usually bahut achhi hai.", "Pichli baar jaldi help ki thi, thanks!",
                  "App bahut badhiya hai, khush hoon.", "Aapki team hamesha helpful rahi hai, shukriya."]),
}
STORY = (["I had guests coming over in the evening so I planned the cooking around this order.",
          "My mother is staying with us this week and she needed these things for her morning routine.",
          "I work from home and placed the order during a short break between meetings.",
          "The delivery partner did call me once but the line was not clear.",
          "I checked the order details again in the app to be sure before writing.",
          "I usually order from the same store every weekend.",
          "My kids were waiting for this since the afternoon.",
          "I had selected the standard delivery option at checkout.",
          "I also tried the chat option in the app but it kept loading.",
          "I am writing this from my office so please reply on email.",
          "My husband placed the order from his phone using my account.",
          "I had added a note for the rider to call before coming.",
          ],
         ["Ghar pe mehmaan aane wale the isliye ye order kiya tha.",
          "Mummy is hafte hamare saath hain aur unko ye subah chahiye tha.",
          "Main ghar se kaam karta hoon, meeting ke beech mein order kiya tha.",
          "Delivery wale ne ek baar call kiya tha par awaaz clear nahi thi.",
          "Likhne se pehle app mein order details dobara check kiye.",
          "Main har weekend isi store se order karta hoon.",
          "Bacche dopahar se iska wait kar rahe the.",
          "Checkout pe normal delivery select ki thi.",
          "App ka chat bhi try kiya par loading hi hota raha.",
          "Office se likh raha hoon, email pe reply karna.",
          "Mere husband ne mere account se order kiya tha.",
          "Rider ke liye note daala tha ki aane se pehle call kare.",
          ])
EXTRA = {
    "late_delivery": (["The society guard said nobody came to the gate with a parcel."],
                      ["Society ke guard ne bola koi parcel le ke nahi aaya gate pe."]),
    "missing_item": (["The rest of the items in the order were fine.", "The seal on the bag looked opened."],
                     ["Baaki saare items theek the.", "Bag ki seal khuli hui lag rahi thi."]),
    "damaged_item": (["I can share a photo if needed.", "The rest of the items in the order were fine."],
                     ["Photo chahiye toh bhej sakta hoon.", "Baaki saare items theek the."]),
    "wrong_item": (["I can share a photo of the label if needed."], ["Label ki photo bhej sakta hoon."]),
}
GREET = (["Hi,", "Hello team,", "Hey,", "Dear support,", "Good evening,", ""],
         ["Hi,", "Hello bhaiya,", "Namaste,", "Hello ji,", "Arre,", ""])


def ctx(r, hing, oid, city, intent):
    parts = []
    if oid and city and intent in ("payment_issue", "cancel_order", "other", "refund_status"):
        parts.append(r.choice([f"Order ID {oid}, I am in {city}.", f"I am from {city}, order {oid}."] if not hing else
                              [f"Order ID {oid}, main {city} se hoon.", f"{city} se likh raha hoon, order {oid}."]))
    elif oid and city:
        parts.append(r.choice([f"My order {oid} was to be delivered in {city}.", f"Order {oid}, delivery address in {city}.",
                               f"I live in {city} and my order number is {oid}."] if not hing else
                              [f"Mera order {oid} {city} mein deliver hona tha.", f"Order {oid}, address {city} ka hai.",
                               f"Main {city} se hoon, order number {oid} hai."]))
    elif oid:
        parts.append(r.choice([f"Order ID {oid}.", f"This is about order {oid}.", f"Regarding order no. {oid}."] if not hing else
                              [f"Order ID {oid} hai.", f"Order {oid} ke baare mein.", f"Order no. {oid} ki baat hai."]))
    elif city:
        parts.append(r.choice([f"I am ordering from {city}.", f"I stay in {city}."] if not hing else
                              [f"Main {city} se order karta hoon.", f"Main {city} mein rehti hoon."]))
    return parts


HELD_PRODUCTS = PRODUCTS[-8:]
HELD_CITIES = CITIES[-5:]


def pick(r, items, split, held_n=1):
    """Train/val never see the last held_n entries; test draws from them half the time."""
    if split == "test" and r.random() < 0.5:
        return r.choice(items[-held_n:])
    return r.choice(items[:-held_n])


def make_row(r: random.Random, idx: int, split: str) -> dict:
    intent = r.choices(INTENTS, [14, 14, 15, 13, 12, 12, 10, 10])[0]
    hing = r.random() < 0.4
    if intent in ("refund_status", "cancel_order", "other"):
        sentiment = r.choices(["negative", "neutral", "positive"], [3, 5, 2])[0]
    else:
        sentiment = r.choices(["negative", "neutral"], [7, 3])[0]
    if intent == "other":
        sentiment = r.choices(["neutral", "positive", "negative"], [6, 3, 1])[0]
    L = 1 if hing else 0
    oid = order_id(r) if r.random() < (0.35 if intent == "other" else 0.8) else None
    city = pick(r, CITIES, split, len(HELD_CITIES)) if r.random() < 0.5 else None

    issue_t = pick(r, ISSUE[intent][L], split)
    needs_p = "{p}" in issue_t
    product = pick(r, PRODUCTS, split, len(HELD_PRODUCTS)) if needs_p else None
    want_amt = intent in ("refund_status", "payment_issue") and "{a}" in issue_t
    a_txt, a_val = amount(r) if want_amt else (None, None)
    if not want_amt and intent in ("missing_item", "damaged_item", "wrong_item", "cancel_order", "late_delivery") \
            and r.random() < 0.35:
        a_txt, a_val = amount(r)
    issue = issue_t.format(p=product or "", a=a_txt or "")

    sents = []
    g = r.choice(GREET[L])
    if g:
        sents.append(g)
    pos_open = sentiment == "positive" and r.random() < 0.6
    pos_lines = r.sample(TONE["positive"][L], len(TONE["positive"][L]))
    if pos_open:
        sents.append(pos_lines.pop())
    sents += ctx(r, hing, oid, city, intent)
    sents.append(issue)
    if a_txt and not want_amt:
        sents.append(r.choice([f"The order value was {a_txt}.", f"I paid {a_txt} for it.", f"Total bill was {a_txt}."]
                              if not hing else [f"Order {a_txt} ka tha.", f"Maine {a_txt} pay kiye the.",
                                                f"Total bill {a_txt} ka tha."]))
    pool = distractors(r, hing, 5)
    sents += pool[:r.randint(1, 2)]
    pool = pool[2:]
    if sentiment != "positive" or not pos_open or r.random() < 0.3:
        sents.append(r.choice(TONE[sentiment][L]) if sentiment != "positive" else pos_lines.pop())
    sents.append(r.choice(REQUEST[intent][L]))
    if sentiment == "positive" and r.random() < 0.5:
        sents.append("Thank you!" if not hing else "Thank you ji!")
    text = " ".join(s for s in sents if s)
    target = r.choice([r.randint(30, 50), r.randint(45, 80), r.randint(70, 115)])
    pool += r.sample(STORY[L], len(STORY[L])) + list(EXTRA.get(intent, ([], []))[L])
    while len(text.split()) < target and pool:
        sents.insert(r.randint(max(1, len(sents) - 3), len(sents) - 1), pool.pop())
        text = " ".join(s for s in sents if s)
    out = {"intent": intent, "sentiment": sentiment, "order_id": oid, "product_name": product, "city": city,
           "amount_inr": a_val}
    return {"id": f"{split}-{idx:05d}", "input": text, "output": out, "lang": "hinglish" if hing else "en"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seen = set()
    sizes = {"train": 1600, "val": 200, "test": 200}
    seeds = {"train": 11, "val": 22, "test": 33}
    for split, n in sizes.items():
        r = random.Random(seeds[split])
        rows = []
        while len(rows) < n:
            row = make_row(r, len(rows) + 1, split)
            wc = len(row["input"].split())
            if row["input"] in seen or not (30 <= wc <= 120):
                continue
            seen.add(row["input"])
            rows.append(row)
        with (OUT / f"{split}.jsonl").open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps({"id": row["id"], "input": row["input"], "output": row["output"]},
                                    ensure_ascii=False) + "\n")
        hing = sum(x["lang"] == "hinglish" for x in rows) / n
        print(split, n, f"hinglish={hing:.0%}")


if __name__ == "__main__":
    main()
