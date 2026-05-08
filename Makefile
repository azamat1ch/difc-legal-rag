PYTHONPATH := src
PYTHON := .venv/bin/python
PHASE ?= warmup
WORKERS ?= 5

lint:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m compileall src tests

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -t .

eda:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m agentic_legal_rag eda --phase $(PHASE)

manifest:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m agentic_legal_rag manifest --phase $(PHASE)

manifest-csv:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m agentic_legal_rag manifest --export-csv data/processed/labels/$(PHASE)_gold_manifest.csv

ingest:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m agentic_legal_rag ingest --phase $(PHASE) --workers $(WORKERS)

normalize:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m agentic_legal_rag normalize --phase $(PHASE)

enrich:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m agentic_legal_rag enrich --phase $(PHASE)

build-db:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m agentic_legal_rag build-db --phase $(PHASE)

summarize:
	bash -c 'set -a && source .env && set +a && PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/generate_page_summaries.py'

load-summaries:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/load_summaries.py

load-summaries-embed:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/load_summaries.py --embed

cache-plans:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/cache_plans.py --workers $(WORKERS)

TUNE_ARGS ?=
tune:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/tune_retrieval.py $(TUNE_ARGS)

tune-grid:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/tune_retrieval.py --full

dev:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m agentic_legal_rag build-submission --phase $(PHASE) --limit 10 --artifact-label dev --page-selector --search-planner --workers $(WORKERS)

submission:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m agentic_legal_rag build-submission --phase $(PHASE) --with-archive --page-selector --search-planner --workers $(WORKERS)

submit:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m agentic_legal_rag submit --phase $(PHASE)

submission-status:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m agentic_legal_rag submission-status $(UUID)

eval:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m agentic_legal_rag eval --phase $(PHASE) \
		--artifact artifacts/submissions/$(PHASE)/submission.json \
		--output artifacts/submissions/$(PHASE)/eval-result.json

eval-retrieval:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m agentic_legal_rag eval-retrieval --phase $(PHASE) --search-planner --page-selector --workers $(WORKERS)
