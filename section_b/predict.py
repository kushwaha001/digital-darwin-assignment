"""python predict.py --model-dir <folder or Hugging Face repo> --input test.jsonl --output preds.jsonl

Works with a LoRA adapter (folder or HF repo containing adapter_config.json), a merged model, or a base
model with no fine-tuning. Writes one {"id", "output"} line per input row, in the same order. Raw
generations go to <output>.raw.jsonl, which evaluate.py uses for the valid-JSON share.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_common import build_prompt, parse_output  # noqa: E402


def adapter_base(model_dir: str) -> str | None:
    p = Path(model_dir)
    if p.is_dir():
        cfg = p / "adapter_config.json"
        return json.loads(cfg.read_text())["base_model_name_or_path"] if cfg.exists() else None
    try:
        from huggingface_hub import hf_hub_download
        cfg = hf_hub_download(model_dir, "adapter_config.json")
        return json.loads(Path(cfg).read_text())["base_model_name_or_path"]
    except Exception:  # noqa: BLE001 - not an adapter repo
        return None


def load(model_dir: str, load_4bit: bool = False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    base = adapter_base(model_dir)
    kw = {"dtype": dtype}
    if load_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16)
    if base:
        from peft import PeftModel
        tok = AutoTokenizer.from_pretrained(model_dir if Path(model_dir, "tokenizer_config.json").exists()
                                            or not Path(model_dir).is_dir() else base)
        model = AutoModelForCausalLM.from_pretrained(base, **kw)
        model = PeftModel.from_pretrained(model, model_dir)
    else:
        tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForCausalLM.from_pretrained(model_dir, **kw)
    if not load_4bit:
        model.to(device)
    model.eval()
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok, model, device


@torch.no_grad()
def generate(tok, model, device, texts: list[str], max_new_tokens: int) -> list[str]:
    prompts = [build_prompt(tok, t) for t in texts]
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=int(os.environ.get("BATCH_SIZE", 16)))
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--load-4bit", action="store_true")
    a = ap.parse_args()

    rows = [json.loads(x) for x in Path(a.input).read_text(encoding="utf-8").splitlines() if x.strip()]
    tok, model, device = load(a.model_dir, a.load_4bit)
    out_path = Path(a.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = Path(str(out_path) + ".raw.jsonl")
    with out_path.open("w", encoding="utf-8") as fo, raw_path.open("w", encoding="utf-8") as fr:
        for i in range(0, len(rows), a.batch_size):
            batch = rows[i:i + a.batch_size]
            gens = generate(tok, model, device, [r["input"] for r in batch], a.max_new_tokens)
            for r, g in zip(batch, gens):
                parsed, valid = parse_output(g)
                fo.write(json.dumps({"id": r["id"], "output": parsed}, ensure_ascii=False) + "\n")
                fr.write(json.dumps({"id": r["id"], "raw": g, "valid_json": valid}, ensure_ascii=False) + "\n")
            print(f"{min(i + a.batch_size, len(rows))}/{len(rows)}", file=sys.stderr)


if __name__ == "__main__":
    main()
