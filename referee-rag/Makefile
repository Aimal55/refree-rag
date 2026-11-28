.PHONY: install lint format test qdrant-up qdrant-down ingest inspect api eval-baseline

install:
	python -m pip install -e .[dev]

lint:
	ruff check src tests eval scripts

format:
	ruff format src tests eval scripts

test:
	pytest

qdrant-up:
	docker compose up -d qdrant

qdrant-down:
	docker compose down

ingest:
	python scripts/ingest.py

inspect:
	python scripts/inspect_chunks.py

api:
	uvicorn referee_rag.api.main:app --reload

eval-baseline:
	python -m eval.run_eval --config baseline --name baseline_v1
