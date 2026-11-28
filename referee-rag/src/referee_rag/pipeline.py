"""Single public entry point for the referee RAG pipeline."""

import time

from sentence_transformers import SentenceTransformer

from .config import load_config
from .graph.build import build_graph
from .generation.llm import make_llm
from .retrieval.dense import DenseRetriever
from .schemas import AskResponse, PipelineConfig, TraceStep
from .settings import settings


def run_pipeline(
    question: str,
    config: PipelineConfig | None = None,
    retriever: object | None = None,
    llm: object | None = None,
) -> AskResponse:
    """Run retrieval and generation and return the stable response shape."""

    pipeline_config = config or load_config("baseline")
    if retriever is None:
        embeddings = SentenceTransformer(pipeline_config.embedding_model)
        retriever = DenseRetriever(embeddings, settings.qdrant_url, settings.qdrant_collection)
    if llm is None:
        llm = make_llm(pipeline_config.model)

    started = time.perf_counter()
    initial = {
        "question": question,
        "config": pipeline_config,
        "chunks": [],
        "trace": [],
        "cost_usd": 0.0,
    }
    final = build_graph(retriever, llm).invoke(initial)
    latency = (time.perf_counter() - started) * 1000

    trace = list(final.get("trace", []))
    trace.append(TraceStep(step="total", status="done", duration_ms=latency, detail="pipeline"))
    return AskResponse(
        ruling=str(final.get("ruling", "")),
        explanation=str(final.get("explanation", "")),
        abstained=bool(final.get("abstained", True)),
        confidence=str(final.get("confidence", "low")),
        verified=bool(final.get("verified", False)),
        citations=list(final.get("citations", [])),
        retrieved_chunks=list(final.get("chunks", [])),
        trace=trace,
        latency_ms=latency,
        cost_usd=float(final.get("cost_usd", 0.0)),
        freshness_note=None,
    )
