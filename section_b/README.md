# Section B: Fine-tuning a small model for Hinglish complaint extraction

Kanishk Kushwaha (23AI030)

Task: turn a customer message (30 to 120 words, about 40% Hinglish) into JSON with `intent`,
`sentiment`, `order_id`, `product_name`, `city` and `amount_inr`, with `null` for anything not in the
message. Model: **Qwen3-1.7B** with LoRA, trained in fp16 on a free Colab T4.

Hugging Face adapter: `https://huggingface.co/kanishk001/qwen3-1.7b-hinglish-complaint-lora`

## Install

Python 3.11, and a CUDA GPU for training (a CPU works for `predict.py`, slowly).

```bash
cd section_b
pip install -r requirements.txt
```

## Commands

```bash
python scripts/make_dataset.py           # rebuild data/train|val|test.jsonl (fixed seeds)
python scripts/check_dataset.py          # automatic checks + 100-row sample for the hand check
python -m pytest -q tests                # tests for scratch.sdpa

# base model, no fine-tuning
python predict.py --model-dir Qwen/Qwen3-1.7B --input data/test.jsonl --output results/preds_base.jsonl
python evaluate.py --gold data/test.jsonl --pred results/preds_base.jsonl --name base

# fine-tune (about 30 minutes on a T4) and evaluate
python train.py --model Qwen/Qwen3-1.7B --out outputs/qwen3-1.7b-lora
python predict.py --model-dir outputs/qwen3-1.7b-lora --input data/test.jsonl --output results/preds_finetuned.jsonl
python evaluate.py --gold data/test.jsonl --pred results/preds_finetuned.jsonl --name finetuned

# upload, then test the uploaded copy exactly as a grader would
python scripts/push_to_hub.py --adapter outputs/qwen3-1.7b-lora --repo kanishk001/qwen3-1.7b-hinglish-complaint-lora
python predict.py --model-dir kanishk001/qwen3-1.7b-hinglish-complaint-lora --input data/test.jsonl --output results/preds_finetuned_from_hub.jsonl
python evaluate.py --gold data/test.jsonl --pred results/preds_finetuned_from_hub.jsonl --name finetuned_from_hub
python scripts/report.py                 # writes results/report.md (table + 5 errors)
```

`notebooks/finetune_colab_t4.ipynb` runs all of these in order on Colab.

`predict.py` accepts a local folder or a Hugging Face repo. If it finds `adapter_config.json`, it loads
the base model named there and attaches the adapter. Otherwise it loads the folder as a full model. It
writes `{"id", "output"}` per input row in input order, and the raw generations to
`<output>.raw.jsonl`. Input rows without an `output` field are fine.

## How the data was made

No LLM was used. `scripts/make_dataset.py` builds each message from hand-written sentence templates in
English and Hinglish: a greeting, an order or city line, one issue sentence for the intent, an optional
money line, filler and distractor sentences, a tone sentence that sets the sentiment, and a request.
Slots are filled with random order IDs in six formats (`OD48213`, `ORD-2026-11873`, `SM1029384`,
`4471029`, `O1234`, `BB31K9471`), 54 products, 27 cities and money in nine formats (`Rs 499`, `₹1,299`,
`INR 250`, `250 rupees`, `Rs. 89.50` and others). Distractor numbers (quantities, slot times, dates,
counts) are added on purpose so that the model learns not to read every number as an amount.

Because the generator sets the labels, the labels match the text by construction.
`scripts/check_dataset.py` still checks every row: schema and label sets, 30 to 120 words, each
order_id, product_name and city copied exactly from the text, each amount present in the text, and no
text shared between splits.

| Split | Rows | Hinglish |
|---|---|---|
| train | 1,600 | 40% |
| val | 200 | 39% |
| test | 200 | 40% |

To make the test set measure more than memorisation, it also uses parts that never appear in training:
one issue sentence per intent in each language, 8 products and 5 cities. About half of the test draws
come from these held-out parts.

**Hand check.** 100 random training rows were read against their labels in three rounds. The first two
rounds found generator problems (wrong ordinals, impossible slot times, positive labels on complaints,
contradicting filler lines, messages that were too short), which were fixed. In the final round all 100
rows had correct labels. Details and remaining limits are in `data/manual_check.md`.

## How the models were tested

Both models get the same system prompt (`extract_common.py`), the same chat template with Qwen3
thinking turned off, greedy decoding and at most 128 new tokens, on the same 200 test rows.
`evaluate.py` computes:

- **Valid JSON**: the raw output is a JSON object with all six keys and allowed intent and sentiment labels.
- **Field F1 (micro)** over the six fields. A correct non-null value is a true positive. A wrong non-null
  value is a false positive (and a false negative if the gold value is non-null). A missed value is a
  false negative. Strings are compared case-insensitively after trimming spaces; amounts within Rs 0.01.
- **Exact match**: all six fields correct.

## Results

Measured on the 200 test rows in a free Colab T4 session on 12 December 2026. The third row loads the
adapter back from Hugging Face with `predict.py --model-dir kanishk001/qwen3-1.7b-hinglish-complaint-lora`,
exactly as a grader would, and gives the same numbers.

| Model | Valid JSON | Field F1 (micro) | Exact match |
|---|---|---|---|
| Qwen3-1.7B base (no fine-tuning) | 99.5% | 0.805 | 38.0% |
| Qwen3-1.7B + LoRA | 100.0% | 0.987 | 94.5% |
| Same adapter, loaded from Hugging Face | 100.0% | 0.987 | 94.5% |

| Field | Base F1 | Fine-tuned F1 |
|---|---|---|
| intent | 0.777 | 1.000 |
| sentiment | 0.675 | 0.995 |
| order_id | 0.984 | 1.000 |
| product_name | 0.811 | 0.912 |
| city | 0.922 | 1.000 |
| amount_inr | 0.579 | 1.000 |

The base model already writes valid JSON almost every time. Its weak points are the label sets and the
amount. It invents intents outside the list (for example "replacement"), calls many complaints neutral,
and gets amount_inr right much less often (F1 0.579). Fine-tuning fixes almost all of
this. The validation loss fell to about 0.002 by step 40, which shows how regular the synthetic data is
(see the Limits section).

Loss curve: `results/loss_curve.png` (values in `results/loss_log.csv`).

Training setup: LoRA r = 16, alpha = 32, dropout 0.05 on q, k, v, o, gate, up and down projections
(17.4 M trainable parameters, about 1% of the model); 2 epochs (200 steps, about 18 minutes on a T4);
learning rate 2e-4 with cosine decay and 5% warm-up; batch 8 with gradient accumulation 2; fp16 mixed
precision with the LoRA weights kept in fp32; gradient checkpointing; loss on the answer tokens only.
`train.py --qlora` loads the base in 4-bit for models above 2 B parameters.

## Five errors of the fine-tuned model

The fine-tuned model got 11 of the 200 test rows wrong, with exactly one wrong field in each. Ten of the eleven rows
use a sentence form or a product that was held out of training. The model learned the seen templates
very well but does not always find the edge of a product name in a sentence it has never seen.

**1. test-00014, product_name: gold "eggs tray", predicted "eggs tray party".**
"Aaj delivery bahut late hai, eggs tray party ke liye chahiye tha." This Hinglish sentence ("needed
for a party") is a held-out template. In training, a product name is never followed by another noun,
so the model reads "party" as part of the product. Eight of the eleven errors are this same sentence.

**2. test-00166, product_name: gold "phenyl 1L", predicted "phenyl 1L party".**
Same sentence, and "phenyl 1L" is also a held-out product. Even a size marker such as "1L", which
usually ends a product name in the training data, did not stop the span. Unseen sentence patterns
matter more here than unseen product words.

**3. test-00076, product_name: gold "pressure cooker 5L", predicted "pressure cooker 5L ka dabba".**
"pressure cooker 5L ka dabba pichka hua tha" ("the box of the pressure cooker was crushed") is the
held-out damaged-item template in Hinglish. The model kept the possessive "ka dabba" (its box) inside
the name. Hinglish postpositions such as "ka" and "ki" are a natural span boundary that the training
data does not teach well enough.

**4. test-00039, product_name: gold "dishwash gel", predicted null.**
"Order cancel karo please, dishwash gel do baar order ho gaya galti se." The product is held out, and
in a cancel request the model has mostly seen messages with no product at all. Only 2 of the 5
Hinglish cancel templates contain a product, so the model leaned towards null.

**5. test-00083, sentiment: gold "positive", predicted "neutral".**
The only positive line is "Pichli baar jaldi help ki thi, thanks!" in the middle of a refund-status
message that also says the app chat kept loading. Neutral is a reasonable reading. The gold label comes
from the generator, which marks a row positive whenever it inserts a positive line. This is a label
problem as much as a model problem, and it is listed in `data/manual_check.md`.

## Limits

The test set comes from the same generator as the training set, even with held-out templates, products
and cities. A score near 100% here would not show how the model does on real or LLM-written messages,
which are messier. Real messages would bring typos, emoji, several products in one message, amounts
written in words ("paanch sau"), and cities given only as a locality name. The fine-tuned model is likely to be weakest on those.

## Files

```
train.py, predict.py, evaluate.py, extract_common.py, scratch.py, answers.md
scripts/make_dataset.py, check_dataset.py, report.py, push_to_hub.py
notebooks/finetune_colab_t4.ipynb
data/train.jsonl, val.jsonl, test.jsonl, manual_check_sample.jsonl, manual_check.md
tests/test_scratch.py
results/   (filled by the Colab run)
```
