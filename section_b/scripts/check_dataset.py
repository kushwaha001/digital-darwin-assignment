"""Check the dataset files and draw the 100-row sample for the hand check.

Automatic checks on every row: schema and label sets, 30-120 words, each non-null string field appears
in the text, amount_inr appears in the text in some money format, no text shared between splits.
Writes data/manual_check_sample.jsonl (100 random training rows) for reading by hand.
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "data"
INTENTS = {"late_delivery", "missing_item", "damaged_item", "wrong_item", "refund_status", "payment_issue",
           "cancel_order", "other"}
SENT = {"positive", "neutral", "negative"}
KEYS = ["intent", "sentiment", "order_id", "product_name", "city", "amount_inr"]


def money_in_text(v: float, text: str) -> bool:
    nums = re.findall(r"\d[\d,]*(?:\.\d+)?", text)
    return any(abs(float(n.replace(",", "")) - float(v)) < 1e-6 for n in nums)


def check(path: Path) -> list[str]:
    errs = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        r = json.loads(line)
        o, t = r["output"], r["input"]
        if list(o) != KEYS:
            errs.append(f"{path.name}:{i} keys {list(o)}")
        if o["intent"] not in INTENTS or o["sentiment"] not in SENT:
            errs.append(f"{path.name}:{i} label")
        if not 30 <= len(t.split()) <= 120:
            errs.append(f"{path.name}:{i} length {len(t.split())}")
        for k in ("order_id", "product_name", "city"):
            if o[k] is not None and o[k] not in t:
                errs.append(f"{path.name}:{i} {k} not in text")
        if o["amount_inr"] is not None and not money_in_text(o["amount_inr"], t):
            errs.append(f"{path.name}:{i} amount not in text")
    return errs


def main():
    texts = {}
    errs = []
    for s in ("train", "val", "test"):
        p = D / f"{s}.jsonl"
        errs += check(p)
        texts[s] = {json.loads(x)["input"] for x in p.read_text(encoding="utf-8").splitlines()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if texts[a] & texts[b]:
            errs.append(f"{len(texts[a] & texts[b])} texts shared by {a} and {b}")
    print("rows:", {k: len(v) for k, v in texts.items()}, "errors:", len(errs))
    for e in errs[:20]:
        print(" ", e)
    rows = [json.loads(x) for x in (D / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    sample = random.Random(7).sample(rows, 100)
    with (D / "manual_check_sample.jsonl").open("w", encoding="utf-8") as fh:
        for r in sample:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
