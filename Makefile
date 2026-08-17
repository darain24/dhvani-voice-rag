PYTHON ?= python3
BACKEND_PORT ?= 8001

.PHONY: install install-data dev backend frontend test benchmark ablation ingest

install:
	$(PYTHON) -m venv .venv
	.venv/bin/pip install -e 'backend[dev,ml]'
	cd frontend && npm install

install-data:
	.venv/bin/pip install -e 'backend[data]'

dev:
	@echo "Run 'make backend' and 'make frontend' in separate terminals"

backend:
	cd backend && ../.venv/bin/uvicorn app.main:app --reload --port $(BACKEND_PORT)

frontend:
	cd frontend && npm run dev

test:
	cd backend && ../.venv/bin/pytest -q

benchmark:
	cd backend && ../.venv/bin/python -m scripts.benchmark --queries 60 --mode offline

ablation:
	cd backend && ../.venv/bin/python -m scripts.evaluate_chunking

ingest:
	.venv/bin/python -m scripts.ingest_msmarco --languages en hi ta --limit 1000 --strategy metadata --output backend/data/index/chunks.jsonl
