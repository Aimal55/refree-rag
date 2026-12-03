"""LangGraph state for the retrieve-generate baseline."""

from typing import TypedDict

from ..schemas import Chunk, PipelineConfig, TraceStep


class GraphState(TypedDict, total=False):
    """Data passed between the retrieval and generation nodes."""

    question: str
    config: PipelineConfig
    metadata_filters: dict[str, str | int | list[str | int]] | None
    query_variants: list[str]
    ranked_chunks: list[Chunk]
    chunks: list[Chunk]
    supersedes_injected_ids: list[str]
    cross_ref_expanded_ids: list[str]
    ruling: str
    explanation: str
    abstained: bool
    confidence: str
    cited_chunk_ids: list[str]
    invalid_citation_ids: list[str]
    trace: list[TraceStep]
    input_tokens: int
    output_tokens: int
    cache_hits: int
    api_calls: int
    llm_latency_ms: float
    wait_ms: float
    parse_error: str | None
    rewrite_parse_error: str | None
    answer_parse_error: str | None
    verified: bool | None
    verification_reason: str | None
    retried: bool
    final_context_ids: list[str]
    retry_note: str
