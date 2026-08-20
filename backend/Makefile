BACKEND_PORT ?= 8001

.PHONY: backend test ingest install-data frontend

backend:
	../.venv/bin/uvicorn app.main:app --loop asyncio --port $(BACKEND_PORT)

test:
	../.venv/bin/pytest -q

ingest:
	$(MAKE) -C .. ingest

install-data:
	$(MAKE) -C .. install-data

frontend:
	$(MAKE) -C .. frontend
