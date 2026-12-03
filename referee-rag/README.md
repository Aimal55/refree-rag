# referee-rag

A modular question-answering system for IFAB Laws of the Game 2026/27, built around a baseline dense RAG pipeline with citations and a repeatable evaluation harness.

## Architecture

```mermaid
flowchart TD
    A[Question] --> B[Dense retrieve]
    B --> C[Structured Gemini answer]
    C --> D[AnswerResult]
    E[Local Qdrant] --> B
```

The baseline is a two-node LangGraph pipeline: dense retrieval followed by generation.
Advanced retrieval techniques are disabled.

## Quick start

```bash
uv sync --extra dev
Copy-Item .env.example .env
uv run uvicorn referee_rag.api.main:app --reload
```

Open `http://localhost:8000/docs` for the API.

## Add documents

1. Add source metadata to `data_sources.yaml`.
2. Put source PDFs in `data/raw`.
3. Run `make ingest` or `python scripts/ingest.py --download --parse --chunk --index`.
4. Inspect processed files with `make inspect`.

No Laws of the Game text is included in this repository.

## Run baseline evaluation

```bash
uv run python -m eval.run_eval --config baseline --name baseline_v1 --limit 3 --split dev
```

This smoke run selects one dev question per difficulty. The evaluation reads only
`eval/golden_set.jsonl`; it never falls back to the example file.

## LangSmith

Set the LangSmith environment variables and pass `--langsmith` to evaluation:

```bash
uv run python -m eval.run_eval --config baseline --name baseline_v1 --langsmith
```

## Phase plan: baseline -> evaluate -> add one technique -> re-evaluate

1. Establish the dense baseline and a golden set.
2. Record baseline retrieval and answer metrics.
3. Enable exactly one advanced config flag.
4. Implement that one technique only.
5. Re-run the same evaluation and compare against the baseline.

## Source-priority retrieval experiment

`configs/source_priority_v1.yaml` preserves the dense-score top-k order and appends up to three chunks linked through `supersedes`. The context labels amendment relationships, and prompt `gen_v2` instructs the assistant how to handle circulars, competition options, and trials. Hybrid search and metadata filtering remain disabled.

Run the dev-only retrieval check without making LLM calls:

```bash
uv run python -m eval.retrieval_priority_check
```
