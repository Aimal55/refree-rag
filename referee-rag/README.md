# referee-rag

A modular question-answering system for IFAB Laws of the Game 2026/27, built around a baseline dense RAG pipeline with citations and a repeatable evaluation harness.

## Architecture

```mermaid
flowchart TD
    A[Question] --> B[Retrieve]
    B --> C[Metadata Filter*]
    C --> D[Rerank*]
    D --> E[Cross-reference Expand*]
    E --> F[Verify*]
    F --> G[Structured Answer]
    G --> H[AskResponse]

    I[Qdrant Dense Vector] --> B
    J[Anthropic Claude] --> G
```

Asterisked nodes are pass-through stubs in baseline mode and are enabled only by configuration.

## Quick start

```bash
python -m venv .venv
.venv/Scripts/activate
pip install -e .[dev]
cp .env.example .env
make qdrant-up
make api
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
make eval-baseline
```

The placeholder golden set is not a real ruling set. Replace `eval/golden_set.example.jsonl` or pass `--golden` with a reviewed JSONL file.

## LangSmith

Set the LangSmith environment variables and pass `--langsmith` to evaluation:

```bash
python -m eval.run_eval --config baseline --name baseline_v1 --langsmith
```

## Phase plan: baseline -> evaluate -> add one technique -> re-evaluate

1. Establish the dense baseline and a golden set.
2. Record baseline retrieval and answer metrics.
3. Enable exactly one advanced config flag.
4. Implement that one technique only.
5. Re-run the same evaluation and compare against the baseline.
