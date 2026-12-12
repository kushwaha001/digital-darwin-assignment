"""Score predictions against gold rows.

python evaluate.py --gold data/test.jsonl --pred results/preds_finetuned.jsonl --name finetuned

Metrics
- valid_json: share of raw generations that are a JSON object with all six keys and allowed labels
  (read from <pred>.raw.jsonl; if missing, every prediction is counted as valid).
- field_f1: micro F1 over the six fields. Per field and row: a correct non-null prediction is a TP;
  a wrong non-null prediction is an FP (and an FN if gold is non-null); a null prediction for a
  non-null gold is an FN. Strings compare case-insensitively after trimming; amounts within Rs 0.01.
- exact_match: share of rows where all six fields match.
Writes results/metrics_<name>.json and prints per-field F1.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from extract_common import KEYS


def norm(k, v):
    if v is None:
        return None
    if k == "amount_inr":
        try:
            return round(float(v), 2)
        except (TypeError, ValueError):
            return "bad"
    s = " ".join(str(v).split()).casefold()
    return s.lstrip("#") if k == "order_id" else s


def score(gold: list[dict], pred: dict, raw_valid: dict | None) -> dict:
    tp = {k: 0 for k in KEYS}
    fp = dict(tp)
    fn = dict(tp)
    exact = 0
    errors = []
    for g in gold:
        p = pred.get(g["id"], {k: None for k in KEYS})
        all_ok = True
        for k in KEYS:
            gv, pv = norm(k, g["output"].get(k)), norm(k, p.get(k))
            if gv == pv:
                if gv is not None:
                    tp[k] += 1
                continue
            all_ok = False
            if pv is not None:
                fp[k] += 1
            if gv is not None:
                fn[k] += 1
        exact += int(all_ok)
        if not all_ok:
            errors.append({"id": g["id"], "input": g["input"], "gold": g["output"], "pred": p})

    def f1(t, f_p, f_n):
        prec = t / (t + f_p) if t + f_p else 0.0
        rec = t / (t + f_n) if t + f_n else 0.0
        return 2 * prec * rec / (prec + rec) if prec + rec else 0.0

    T, P, N = sum(tp.values()), sum(fp.values()), sum(fn.values())
    n = len(gold)
    valid = (sum(raw_valid.get(g["id"], False) for g in gold) / n) if raw_valid is not None else 1.0
    return {"n": n, "valid_json": round(valid, 4), "field_f1": round(f1(T, P, N), 4),
            "exact_match": round(exact / n, 4),
            "per_field_f1": {k: round(f1(tp[k], fp[k], fn[k]), 4) for k in KEYS},
            "errors": errors}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--name", default="model")
    ap.add_argument("--outdir", default="results")
    a = ap.parse_args()
    gold = [json.loads(x) for x in Path(a.gold).read_text(encoding="utf-8").splitlines() if x.strip()]
    pred = {}
    for x in Path(a.pred).read_text(encoding="utf-8").splitlines():
        if x.strip():
            r = json.loads(x)
            pred[r["id"]] = r.get("output") or {}
    raw_p = Path(a.pred + ".raw.jsonl")
    raw_valid = None
    if raw_p.exists():
        raw_valid = {}
        for x in raw_p.read_text(encoding="utf-8").splitlines():
            if x.strip():
                r = json.loads(x)
                raw_valid[r["id"]] = bool(r.get("valid_json"))
    res = score(gold, pred, raw_valid)
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"metrics_{a.name}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "errors"}, indent=2))


if __name__ == "__main__":
    main()
