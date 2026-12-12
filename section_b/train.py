"""LoRA (or 4-bit QLoRA) fine-tuning for the extraction task. Built for a free Colab/Kaggle T4 (fp16).

python train.py --model Qwen/Qwen3-1.7B --out outputs/qwen3-1.7b-lora
python train.py --model Qwen/Qwen3-4B --qlora --out outputs/qwen3-4b-qlora     # 4-bit for models over 2B

Loss is computed only on the answer tokens (the JSON plus end-of-turn), not on the prompt.
Saves the adapter, the tokenizer, results/loss_log.csv and results/loss_curve.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments,
                          set_seed)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from extract_common import build_prompt, target_text  # noqa: E402


def load_rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


class Collator:
    def __init__(self, tok, max_len: int):
        self.tok, self.max_len = tok, max_len

    def encode(self, row):
        prompt = build_prompt(self.tok, row["input"])
        answer = target_text(row["output"]) + (self.tok.eos_token or "")
        p_ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = self.tok(answer, add_special_tokens=False)["input_ids"]
        ids = (p_ids + a_ids)[: self.max_len]
        labels = ([-100] * len(p_ids) + a_ids)[: self.max_len]
        return ids, labels

    def __call__(self, batch):
        enc = [self.encode(r) for r in batch]
        width = max(len(i) for i, _ in enc)
        pad = self.tok.pad_token_id
        ids = torch.full((len(enc), width), pad, dtype=torch.long)
        lab = torch.full((len(enc), width), -100, dtype=torch.long)
        att = torch.zeros((len(enc), width), dtype=torch.long)
        for j, (i, l) in enumerate(enc):  # right padding for training
            ids[j, : len(i)] = torch.tensor(i)
            lab[j, : len(l)] = torch.tensor(l)
            att[j, : len(i)] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


def plot_loss(log_history: list[dict], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    train = [(h["step"], h["loss"]) for h in log_history if "loss" in h]
    val = [(h["step"], h["eval_loss"]) for h in log_history if "eval_loss" in h]
    with (out_dir / "loss_log.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["step", "split", "loss"])
        w.writerows([(s, "train", v) for s, v in train] + [(s, "val", v) for s, v in val])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=150)
    if train:
        ax.plot(*zip(*train), label="train", color="#2a6fdb", linewidth=1.6)
    if val:
        ax.plot(*zip(*val), label="validation", color="#e07a1f", linewidth=1.6, marker="o", markersize=3)
    ax.set_xlabel("step")
    ax.set_ylabel("loss (answer tokens)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "loss_curve.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--out", default=str(HERE / "outputs" / "qwen3-1.7b-lora"))
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--qlora", action="store_true", help="load the base in 4-bit (needed above 2B params)")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=-1, help="for smoke tests")
    a = ap.parse_args()
    set_seed(a.seed)

    cuda = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {"dtype": torch.float16 if cuda else torch.float32}
    if a.qlora:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(a.model, **kw)
    model.config.use_cache = False
    if a.qlora:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    elif cuda:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    lcfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lcfg)
    # T4 has no bf16; fp16 mixed precision needs the trainable LoRA weights in fp32.
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    train_rows = load_rows(Path(a.data) / "train.jsonl")
    val_rows = load_rows(Path(a.data) / "val.jsonl")
    args = TrainingArguments(
        output_dir=a.out, per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.grad_accum, num_train_epochs=a.epochs, max_steps=a.max_steps,
        learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=0.05, weight_decay=0.0,
        logging_steps=5, eval_strategy="steps", eval_steps=20, save_strategy="no",
        fp16=cuda, bf16=False, report_to="none", remove_unused_columns=False, seed=a.seed,
        dataloader_num_workers=0)
    trainer = Trainer(model=model, args=args, train_dataset=train_rows, eval_dataset=val_rows,
                      data_collator=Collator(tok, a.max_len))
    trainer.train()
    trainer.evaluate()
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    plot_loss(trainer.state.log_history, Path(a.results))
    (Path(a.results) / "train_config.json").write_text(json.dumps(vars(a), indent=2))
    print("saved adapter to", a.out)


if __name__ == "__main__":
    main()
