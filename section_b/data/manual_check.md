# Hand check of the dataset

`scripts/check_dataset.py` draws 100 random training rows (seed 7) into `manual_check_sample.jsonl`.
Each row was read against its label: intent, sentiment, and whether each extracted field is present in
the text, copied exactly, and is the right span.

The check was done in three rounds. The first two rounds found problems in the generator, which was
fixed and run again. The third round is on the final files.

## Round 1 and 2: problems found and fixed in the generator

| Problem | Example | Fix |
|---|---|---|
| Wrong ordinal | "placed on the 22th" | ordinal() helper |
| Impossible slot times | "slot was 6 to 12 am" | slots built as h to h+2 am/pm |
| Two different slot times in one message | "subah 7 se 9 ... shaam 6 se 8" | at most one slot sentence |
| Positive label on angry or complaint messages | missing item + "App bahut badhiya hai" | complaints are now only negative or neutral |
| Positive label with no positive words in the text | refund status, labelled positive | every positive row now has a positive sentence |
| Same sentence twice | "Thanks for the quick help last time!" twice | positive lines drawn without repeats |
| "Order was to be delivered" on payment-failure messages | payment_issue with delivery wording | delivery wording only for delivery intents |
| Story lines that contradict the intent | "guard said nobody came" on a damaged item | such lines moved to intent-specific pools |
| Messages only 30 to 61 words | brief asks for 30 to 120 | length target drawn from 30 to 115 words |

## Round 3: final files

100 of 100 sampled rows had correct labels for all six fields. The automatic checks pass on all
2,000 rows: schema and label sets, 30 to 120 words, every order_id, product_name and city copied
exactly from the text, every amount_inr present in the text, and no text shared between splits.

## Known limits that remain

- The language is cleaner than real chat: no typos, no voice-to-text errors, no emoji.
- Hinglish speakers can switch grammatical gender within one message ("rehti hoon" then "likh raha hoon").
- Filler sentences repeat across rows, so long messages are less varied than short ones.
- Sentiment follows the tone sentences the generator inserts. A human or an LLM labeller may call a
  polite complaint "neutral" where this data says "negative", or the reverse.
- amount_inr is the money the customer states (order value, amount paid, refund or debit). Quantities,
  times, dates and counts in the text are left out on purpose, and the data tests this.
