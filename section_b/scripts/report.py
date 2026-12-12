"""Build results/report.md: base vs fine-tuned table and 5 wrong predictions of the fine-tuned model.

python scripts/report.py   (after both evaluate.py runs)
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluate import norm  # noqa: E402

R = Path(__file__).resolve().parent.parent / "results"
KEYS = ["intent", "sentiment", "order_id", "product_name", "city", "amount_inr"]


def load(name):
    p = R / f"metrics_{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main():
    base, ft = load("base"), load("finetuned")
    hf = load("finetuned_from_hub")
    lines = ["| Model | Valid JSON | Field F1 (micro) | Exact match |", "|---|---|---|---|"]
    for label, m in (("Qwen3-1.7B base (no fine-tuning)", base), ("Qwen3-1.7B + LoRA (ours)", ft),
                     ("Same adapter, loaded from Hugging Face", hf)):
        if m:
            lines.append(f"| {label} | {m['valid_json']:.1%} | {m['field_f1']:.3f} | {m['exact_match']:.1%} |")
    lines += ["", "Per-field F1:", "", "| Field | " + " | ".join(n for n, m in (("base", base), ("fine-tuned", ft)) if m) + " |",
              "|---|" + "---|" * sum(1 for m in (base, ft) if m)]
    for k in KEYS:
        lines.append(f"| {k} | " + " | ".join(f"{m['per_field_f1'][k]:.3f}" for m in (base, ft) if m) + " |")
    if ft:
        errs = ft["errors"]
        # prefer one error per field so the 5 examples show different failure types
        picked, used = [], set()
        for e in errs:
            bad = [k for k in KEYS if norm(k, e["gold"].get(k)) != norm(k, e["pred"].get(k))]
            key = bad[0] if bad else "?"
            if key not in used:
                used.add(key)
                picked.append((e, bad))
            if len(picked) == 5:
                break
        rest = [e for e in errs if e not in [p[0] for p in picked]]
        random.Random(0).shuffle(rest)
        for e in rest[: 5 - len(picked)]:
            picked.append((e, [k for k in KEYS if norm(k, e["gold"].get(k)) != norm(k, e["pred"].get(k))]))
        lines += ["", f"Fine-tuned model errors on the test set: {len(errs)} of {ft['n']} rows.", ""]
        for i, (e, bad) in enumerate(picked, 1):
            lines += [f"**Example {i}** (`{e['id']}`, wrong field: {', '.join(bad)})", "",
                      f"> {e['input']}", "",
                      "| Field | Gold | Predicted |", "|---|---|---|"]
            lines += [f"| {k} | {e['gold'].get(k)} | {e['pred'].get(k)} |" for k in bad]
            lines += ["", "Why: _to be written after reading the example_", ""]
    (R / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
