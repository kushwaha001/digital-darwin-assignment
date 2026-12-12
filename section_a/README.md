# Section A: Saathi Mart multi-agent support system (MCP)

Kanishk Kushwaha (23AI030)

The system reads a customer message (English or Hinglish), plans the work, hands it to three sub-agents
that call tools on three MCP servers, and returns a structured answer with a reply draft and citations.

## Install

Python 3.11 or later.

```bash
cd section_a
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                    # then fill in the values
```

`.env` (or the shell) must set `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`. Any OpenAI-compatible
service works. For local Ollama: `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_API_KEY=ollama`,
`LLM_MODEL=qwen3:8b` (any model with tool calling). Optional `LLM_REASONING_EFFORT=none` turns off
Qwen3 thinking on Ollama, which cut each case from minutes to under a minute on a T4. Start Ollama with
`OLLAMA_CONTEXT_LENGTH=16384`, because its default 4,096-token context is too short for the tool
schemas and shared notes. `DATA_DB` and `DOCS_DIR` default to `data/saathi.db` and `data/kb/` when unset.

## Run

```bash
python -m app.run --input data/cases.jsonl --output out/
```

This writes `out/results.jsonl` (case_id, status, final_answer, citations, and `reason` when abstained)
and one trace per case in `out/traces/<case_id>.jsonl`.

## Test

```bash
make test     # 11 unit tests for the refund rules (no LLM needed)
make eval     # runs the 20 test cases with the configured LLM and writes eval/results.json
make smoke    # scripted offline stand-in instead of an LLM, writes eval/results_offline_stub.json (plumbing only)
make data     # rebuilds data/saathi.db, data/kb/ and the test cases (fixed seed)
```

## Results

`eval/results.json` is a real run of `make eval` with **qwen3:8b** served by Ollama on a free Colab T4
(12 December 2026, `LLM_REASONING_EFFORT=none`, Ollama context 16,384). The per-case answers are in
`eval/results_qwen3_8b.jsonl` and the traces in `eval/traces_qwen3_8b/`. `eval/results_offline_stub.json`
is the same pipeline run with the scripted stand-in (`make smoke`); it only shows that the plumbing and
scoring work and says nothing about model quality.

| Metric | qwen3:8b (real LLM) | offline stub (plumbing only) |
|---|---|---|
| answer accuracy | 0.95 (19/20) | 1.00 |
| correct abstained / clarification | 4/4, no false abstentions | 4/4 |
| sub-agent accuracy | 0.95 | 1.00 |
| tool-choice accuracy | 0.80 | 1.00 |
| citation accuracy | 0.688 (11/16 answered cases) | 1.00 |

Where the policy agent ran, every refund amount, eligibility decision and escalation matched the expected
value, because those values come from tool results. The misses are about tool use:

- T16 ("Surmai fish ... smelled bad") was classified as late delivery, so the policy agent never ran.
  This is the one wrong answer.
- In T05, T09 and T10 the triage agent answered without calling `kb_search`, so the reply has no
  help-article citation. In T10 the account agent also skipped `refunds_list`, so the refund ID is not cited.
- In T18 the account agent looked the customer up through `refunds_list` and never called `order_get`,
  so `orders:O1618` is missing from the citations although the answer is right.

Two earlier real runs exposed faults in my code, which were fixed before the run above. In the first,
the model wrote `as_of` with a comma (`2026-12-01T10,00:00`) and the refund tools rejected it; each
rejected call was retried three times and then treated as an outage, so those cases abstained. Now the
case's `as_of` is always passed to tools that take it, and a rejected call goes back to the agent as an
error result. The second run scored 0.75. It showed the orchestrator obeying the model's "unclear" flag
even when the message had an order ID and a clear issue, abstaining on "I want a refund" instead of
asking for the order, and reporting an order as not found when the account agent had simply not looked
it up. These rules were tightened in `app/agents.py`. Making triage always search the help articles is
the next change for the remaining misses.

## Layout

```
app/run.py          CLI entry point, one failure never stops the run
app/agents.py       orchestrator, triage_agent, account_agent, policy_agent, shared case notes
app/prompts.py      system prompts
app/llm.py          OpenAI-compatible client, 10-call budget per case, text tool-call fallback
app/mcp_hub.py      starts the 3 MCP servers over stdio, retries failed tool calls, traces
app/trace.py        JSONL trace writer
app/stub_llm.py     offline scripted stand-in used only by `make smoke`
servers/helpdesk_kb.py     kb_search (BM25 with a small Hinglish bridge), kb_get_article
servers/crm_db.py          customer_get, orders_list, order_get, refunds_list (read-only SQLite)
servers/refund_policy.py   check_refund_eligibility, compute_refund_amount, escalation_check
servers/policy_rules.py    the refund rules as pure functions (unit tested)
data/generate_data.py      builds saathi.db and kb/KB-001.md ... KB-032.md
data/make_test_cases.py    builds data/test_cases.jsonl (with expected answers) and data/cases.jsonl
eval/evaluate.py           runs the cases and computes the metrics
tests/test_policy_rules.py unit tests
```

## How a case flows

1. The orchestrator makes a plan with one LLM call (JSON list of steps). Triage always runs first.
2. It sends a JSON message `{from, to, goal, inputs}` to `triage_agent`. Triage has only the
   `helpdesk_kb` tools. It decides the category, the order and customer IDs written in the message, the
   reported items, whether the message is clear and answerable, and the help articles.
3. If the message has no order or customer ID, or the issue cannot be told, the status is
   `needs_clarification` and the reply is one question. If the question cannot be answered from order
   records or articles, the status is `abstained` with a reason.
4. `account_agent` has only the `crm_db` tools and looks up the order, customer and refunds. An unknown
   order ID gives `abstained` ("order O9999 was not found").
5. For damaged, missing or wrong items, `policy_agent` has only the `refund_policy` tools. It checks
   eligibility, computes the amount for the reported items and runs the escalation check. If it computed a
   refund but skipped the escalation check, the orchestrator sends it back once with that goal.
6. The orchestrator assembles the answer from the tool results stored in the shared notes, and one more LLM
   call writes the reply (at most 100 words; a template is used if the budget is gone).

No agent is told which tool to use for which case. Each agent sees the tool list of its own server and the
LLM picks the calls. The orchestrator code only decides which agent runs next and checks the results.

Each case has shared notes (`CaseNotes`): the hand-off messages, every tool call with its result, failures,
and the triage summary. Every sub-agent gets a compact view of these notes with its task.

## Decisions worth knowing

- Refund eligibility, amount and escalation in the final answer come from the actual tool outputs, not from
  the LLM's text. Order and customer IDs from triage are kept only if they appear in the message. This
  stops the model from inventing a number or an ID.
- Priority: P1 if the escalation check says escalate (claim above Rs 5,000 or the 4th refund in the 30 days
  before as_of), P2 if a refund is due, otherwise P3.
- Late delivery and refund-status questions are information only: `refund_eligible=false`,
  `refund_amount_inr=null`. The brief gives no rule that makes a late delivery refundable.
- Escalation applies only when a refund is actually due. An ineligible claim creates no refund, so it
  cannot be a 4th refund.
- Windows are inclusive: a perishable item at exactly 48 h is still refundable. A bare date in
  `tier_valid_until` is valid until 23:59:59 IST of that day. Naive timestamps are read as IST.
- The delivery fee is added only when every item of the order is refunded in full and all are eligible.
- Citations: help article IDs, `orders:<id>` for orders looked up, `refunds:<id>` for refunds shown in a
  refund-status answer or that caused an escalation.

## Errors and limits

Every tool call is retried twice on a timeout or transport error (3 attempts, 20 s each). A failure after
that is logged as an `error` event and, for `crm_db` or `refund_policy`, the case ends as `abstained`
with the reason. A call the server rejects (bad arguments) is not retried; the error goes back to the
agent as the tool result so it can correct the call. A KB
failure does not stop the case. Any exception inside a case is caught in `app/run.py`, written to the trace,
and the case is returned as `abstained`. The LLM client stops at 10 calls per case (normal cases use 9).
`FAULT_INJECT_TOOL=<tool>` (optionally `FAULT_INJECT_TIMES=1`) forces failures for testing.

## Trace format

One line per step: `step, agent, event, tool, args, status, latency_ms`. Events: `plan`, `delegate`,
`tool_call`, `tool_result`, `final`, `error`. The orchestrator's `final` line also records `llm_calls`.

## Data

All data is made up. `data/saathi.db` has 166 customers, 622 orders, 1,880 order items and 117 refunds
(2,785 rows) in the exact schema of the brief. `data/kb/` holds 32 help articles, 8 of them in Hinglish.
Customers C0151 to C0166 and orders O1601 to O1626 are hand-built so that the test cases hit each rule
(48 h boundary, 7-day window, coupon split, whole-order fee, Gold expiry, Rs 5,000 limit, 4th refund,
30-day boundary, past as_of). The rest is random with a fixed seed.

The 20 test cases (`data/test_cases.jsonl`) cover 16 answerable cases, 2 unclear messages and 2 that
cannot be answered (unknown order, future prices). The expected amount for each case is worked out in its
`note` field.
