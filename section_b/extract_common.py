"""Prompt, schema and parsing shared by train.py, predict.py and evaluate.py."""
from __future__ import annotations

import json
import re

KEYS = ["intent", "sentiment", "order_id", "product_name", "city", "amount_inr"]
INTENTS = ["late_delivery", "missing_item", "damaged_item", "wrong_item", "refund_status", "payment_issue",
           "cancel_order", "other"]
SENTIMENTS = ["positive", "neutral", "negative"]

SYSTEM = (
    "You extract fields from a customer message sent to an Indian grocery delivery app. The message may be in "
    "English or Hinglish. Reply with one JSON object only, with exactly these keys: "
    "intent (one of late_delivery, missing_item, damaged_item, wrong_item, refund_status, payment_issue, "
    "cancel_order, other), sentiment (positive, neutral or negative), order_id, product_name, city, "
    "amount_inr (a number in rupees). Use null for any field that is not in the message. "
    "Copy order_id, product_name and city exactly as written in the message."
)


def build_prompt(tokenizer, text: str) -> str:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    try:  # Qwen3: turn thinking off so the answer starts with the JSON
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def target_text(output: dict) -> str:
    return json.dumps({k: output.get(k) for k in KEYS}, ensure_ascii=False)


def _first_json(text: str):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def to_number(v):
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return v
    s = re.sub(r"[^\d.]", "", str(v))
    try:
        f = float(s)
    except ValueError:
        return None
    return int(f) if f == int(f) else f


def parse_output(raw: str) -> tuple[dict, bool]:
    """Return (normalised output, valid). valid = raw is a JSON object with all keys and allowed labels."""
    obj = _first_json(raw)
    if not isinstance(obj, dict):
        return {k: None for k in KEYS}, False
    valid = set(KEYS) <= set(obj) and obj.get("intent") in INTENTS and obj.get("sentiment") in SENTIMENTS
    out = {}
    for k in KEYS:
        v = obj.get(k)
        if isinstance(v, str) and v.strip().lower() in ("", "null", "none", "n/a"):
            v = None
        if k == "amount_inr":
            v = to_number(v)
        elif v is not None and not isinstance(v, str):
            v = str(v)
        out[k] = v
    if out["intent"] not in INTENTS:
        out["intent"] = None
    if out["sentiment"] not in SENTIMENTS:
        out["sentiment"] = None
    return out, bool(valid)
