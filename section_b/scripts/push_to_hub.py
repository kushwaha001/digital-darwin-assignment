"""Upload the LoRA adapter to Hugging Face with a short model card.

python scripts/push_to_hub.py --adapter outputs/qwen3-1.7b-lora --repo <hf-username>/qwen3-1.7b-hinglish-complaint-lora
Needs `huggingface-cli login` (or HF_TOKEN) with write access.
"""
import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent

CARD = """---
base_model: {base}
library_name: peft
license: apache-2.0
language: [en, hi]
tags: [lora, information-extraction, hinglish, json]
---
# {name}

LoRA adapter for {base} that turns an English or Hinglish grocery-delivery complaint into JSON with
intent, sentiment, order_id, product_name, city and amount_inr (null when absent).
Trained on 1,600 synthetic messages (about 40% Hinglish) on a free Colab T4 in fp16.

{table}

Usage (from the project's section_b folder):

```bash
python predict.py --model-dir {repo} --input test.jsonl --output preds.jsonl
```

Training: r=16, alpha=32, dropout 0.05, on q/k/v/o/gate/up/down projections, 2 epochs, lr 2e-4 cosine,
loss on answer tokens only. All data is made up. Kanishk Kushwaha, Digital Darwin home assignment.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=str(ROOT / "outputs" / "qwen3-1.7b-lora"))
    ap.add_argument("--repo", required=True)
    ap.add_argument("--private", action="store_true")
    a = ap.parse_args()
    ad = Path(a.adapter)
    base = json.loads((ad / "adapter_config.json").read_text())["base_model_name_or_path"]
    table = ""
    rep = ROOT / "results" / "report.md"
    if rep.exists():
        table = "\n".join(rep.read_text(encoding="utf-8").split("\n\nPer-field")[0].splitlines()[:4])
    (ad / "README.md").write_text(CARD.format(base=base, name=a.repo.split("/")[-1], table=table, repo=a.repo),
                                  encoding="utf-8")
    api = HfApi()
    api.create_repo(a.repo, private=a.private, exist_ok=True)
    api.upload_folder(folder_path=str(ad), repo_id=a.repo, commit_message="Upload LoRA adapter")
    curve = ROOT / "results" / "loss_curve.png"
    if curve.exists():
        api.upload_file(path_or_fileobj=str(curve), path_in_repo="loss_curve.png", repo_id=a.repo)
    print(f"https://huggingface.co/{a.repo}")


if __name__ == "__main__":
    main()
