# referee-rag

A modular question-answering system for IFAB Laws of the Game 2026/27, built around a baseline dense RAG pipeline with citations and a repeatable evaluation harness.

## Project Summary & Results

**Referee-RAG** is a domain-specific regulatory RAG system built over 131 pages of the IFAB Laws of the Game and official circulars using Python, LangChain, LangGraph, and Qdrant. To rigorously evaluate performance, we designed a custom benchmark with a **60-question golden dataset** (tested across 48 dev questions) tracking retrieval, citation accuracy, token cost, and LLM latency. 

Empirical evaluation across advanced retrieval configurations revealed clear engineering insights:
- **Retrieval Gains:** Hybrid sparse/dense search combined with cross-encoder reranking measurably improved ranking quality, increasing **MRR from 0.8656 to 0.8907** (+2.5 points) while maintaining a high **Hit@5 of 95.56%**.
- **Generation Trade-offs:** Advanced prompt variations and cross-reference expansion shifted answer correctness by at most 1–2 questions (hovering around **87.8% to 90.0%** ruling accuracy), demonstrating that on complex regulatory text, model generation is bounded by sample variance and that robust, precise retrieval matters far more than generative complexity.

## Architecture

```mermaid
flowchart TD
    A[Question] --> B[Dense retrieve]
    B --> C[Structured Gemini answer]
    C --> D[AnswerResult]
    E[Local Qdrant] --> B
```

The LangGraph pipeline has a fixed shape: rewrite, retrieve, cross-reference
expansion, generate, and verify. Disabled technique nodes pass state through and
record a `skipped` trace step; the baseline keeps advanced techniques disabled.

## Quick start

```bash
uv sync --extra dev
Copy-Item .env.example .env
uv run uvicorn referee_rag.api.main:app --reload
```

Open `http://localhost:8000/docs` for the API.

## Streamlit interface

The lightweight UI calls the pipeline directly and caches its retriever and
model for the lifetime of the app. It defaults to the baseline config to limit
extra model requests. Run it against the isolated dev index:

```powershell
uv sync --extra ui
$env:QDRANT_LOCAL_PATH = "data\qdrant_local_dev"
uv run --extra ui streamlit run streamlit_app.py
```

Ask questions in the browser at `http://localhost:8501`. Uncached questions can
consume Gemini quota; repeated calls may use the existing disk cache.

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

The Streamlit app enables LangSmith tracing. Set `LANGSMITH_API_KEY` in `.env`;
the app supplies the endpoint, project, agent ID, and local environment metadata.
Evaluation tracing can also be enabled with `--langsmith`:

```bash
uv run --no-sync python -m eval.run_eval --config baseline --name baseline_v1 --langsmith
```

## Advanced retrieval stack

The configs are cumulative on `rerank_v1` (hybrid retrieval, reranking, and
supersedes injection): `decomp_v1` adds query rewriting, `crossref_v1` adds
cross-reference expansion, and `verify_v1` adds answer verification. Each child
config changes only its named technique flag.

Run the dev evaluations with the isolated local index when another process uses
the default Qdrant directory:

```powershell
$env:QDRANT_LOCAL_PATH = "data/qdrant_local_dev"
uv run --no-sync python -m eval.run_eval --config decomp_v1 --name decomp_dev_v1 --split dev
uv run --no-sync python -m eval.run_eval --config crossref_v1 --name crossref_dev_v1 --split dev
uv run --no-sync python -m eval.run_eval --config verify_v1 --name verify_dev_v1 --split dev
uv run --no-sync python -m eval.compare_runs --runs decomp_dev_v1 crossref_dev_v1 verify_dev_v1 --split dev
```

Derive another config while changing only technique flags:

```powershell
uv run --no-sync python -m referee_rag.config_tools derive --parent rerank_v1 --name decomp_v1 --set decomposition=true
```
