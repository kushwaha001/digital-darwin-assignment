PY ?= python

.PHONY: data test eval run smoke

data:
	$(PY) data/generate_data.py
	$(PY) data/make_test_cases.py

test:
	$(PY) -m pytest -q tests

eval:
	$(PY) eval/evaluate.py

run:
	$(PY) -m app.run --input data/cases.jsonl --output out/

# plumbing check without any LLM (scripted stand-in, not a real model)
smoke:
	LLM_MODEL=offline-stub $(PY) eval/evaluate.py --out out_smoke --results-file eval/results_offline_stub.json
