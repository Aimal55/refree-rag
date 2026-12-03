"""Single public entry point for the retrieve-generate RAG baseline."""

from pathlib import Path

from .config import load_config
from .graph.build import build_graph
from .schemas import AnswerResult, PipelineConfig, RetrievedChunk

ROOT = Path(__file__).resolve().parents[2]


def _default_retriever(config: PipelineConfig):
    from .retrieval.local_dense import LocalDenseRetriever

    return LocalDenseRetriever(
        ROOT,
        ROOT / "configs" / "ingestion.yaml",
        source_priority=config.source_priority,
    )


def _default_generator(config: PipelineConfig):
    from .generation.llm import make_llm
    from .generation.runtime import CachedChatModel

    model = make_llm(
        config.generator_model,
        temperature=config.temperature,
        thinking_level=config.thinking_level,
        max_output_tokens=config.max_output_tokens,
    )
    return CachedChatModel(
        model,
        model_name=config.generator_model,
        prompt_version=config.prompt_version,
        temperature=config.temperature,
        cache_dir=ROOT / config.llm_cache_path,
        requests_per_minute=config.requests_per_minute["generator"],
        retries=config.rate_limit_retries,
    )


def _generator_cost(config: PipelineConfig, input_tokens: int, output_tokens: int) -> float:
    if config.free_tier:
        return 0.0
    prices = config.prices_per_million_tokens["generator"]
    return (
        input_tokens * prices["input"] + output_tokens * prices["output"]
    ) / 1_000_000


def run_pipeline(
    question: str,
    config: PipelineConfig | None = None,
    retriever: object | None = None,
    llm: object | None = None,
    metadata_filters: dict[str, str | int | list[str | int]] | None = None,
) -> AnswerResult:
    """Run dense retrieval followed by structured answer generation."""

    pipeline_config = config if config is not None else load_config("baseline")
    if metadata_filters and not pipeline_config.metadata_filter:
        raise ValueError(
            "metadata_filters were supplied, but metadata_filter is disabled in the config."
        )
    selected_retriever = (
        retriever if retriever is not None else _default_retriever(pipeline_config)
    )
    selected_llm = llm if llm is not None else _default_generator(pipeline_config)
    final = build_graph(selected_retriever, selected_llm).invoke(
        {
            "question": question,
            "config": pipeline_config,
            "metadata_filters": metadata_filters,
            "chunks": [],
            "trace": [],
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_hits": 0,
            "llm_latency_ms": 0.0,
            "wait_ms": 0.0,
        }
    )
    input_tokens = int(final.get("input_tokens", 0))
    output_tokens = int(final.get("output_tokens", 0))
    llm_latency_ms = float(final.get("llm_latency_ms", 0.0))
    wait_ms = float(final.get("wait_ms", 0.0))
    chunks = final.get("chunks", [])
    return AnswerResult(
        ruling=str(final.get("ruling", "")),
        explanation=str(final.get("explanation", "")),
        abstained=bool(final.get("abstained", True)),
        confidence=str(final.get("confidence", "low")),
        cited_chunk_ids=list(final.get("cited_chunk_ids", [])),
        invalid_citation_ids=list(final.get("invalid_citation_ids", [])),
        retrieved_chunks=[
            RetrievedChunk(
                id=chunk.id,
                source=chunk.source,
                clause=chunk.clause,
                status=chunk.status,
                score=chunk.score,
            )
            for chunk in chunks
        ],
        trace=list(final.get("trace", [])),
        llm_latency_ms=llm_latency_ms,
        wait_ms=wait_ms,
        latency_ms=llm_latency_ms + wait_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=_generator_cost(pipeline_config, input_tokens, output_tokens),
        parse_error=final.get("parse_error"),
        cache_hits=int(final.get("cache_hits", 0)),
    )
