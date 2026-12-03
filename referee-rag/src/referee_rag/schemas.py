"""Shared Pydantic request, response, chunk, and evaluation models."""

from typing import Literal

from pydantic import BaseModel, Field


class PipelineConfig(BaseModel):
    """Configurable parameters for the retrieve-generate baseline."""

    hybrid: bool = False
    metadata_filter: bool = False
    source_priority: bool = False
    decomposition: bool = False
    cross_ref: bool = False
    rerank: bool = False
    verify: bool = False
    verifier_model: str | None = None
    top_k: int = 5
    generator_model: str
    judge_model: str
    temperature: float
    thinking_level: Literal["minimal", "low", "medium", "high", "xhigh"]
    max_output_tokens: int
    prompt_version: str
    judge_prompt_version: str
    requests_per_minute: dict[str, int]
    max_concurrency: int
    prices_per_million_tokens: dict[str, dict[str, float]]
    free_tier: bool = True
    llm_cache_path: str = "data/llm_cache"
    rate_limit_retries: int = 3


class Chunk(BaseModel):
    """A retrieved or indexed document chunk."""

    id: str
    source: str
    law: str
    law_title: str = ""
    clause: str = ""
    section_title: str = ""
    status: str = "law"
    text: str
    context: str = ""
    priority: int = 100
    supersedes: list[str] = Field(default_factory=list)
    references: list[str] = Field(default_factory=list)
    token_count: int = 0
    score: float = 0.0
    found_by: list[str] = Field(default_factory=list)
    cited: bool = False


class Citation(BaseModel):
    """A source citation attached to an answer claim."""

    id: str
    source: str
    law: str
    clause: str
    snippet: str


class TraceStep(BaseModel):
    """Timing and status for one LangGraph node."""

    name: str
    status: Literal["done", "error", "skipped"]
    duration_ms: float
    detail: str = ""


class RetrievedChunk(BaseModel):
    """Compact retrieval metadata returned with an answer."""

    id: str
    source: str
    clause: str
    status: str
    score: float


class AnswerResult(BaseModel):
    """Public answer and runtime details for the two-node pipeline."""

    ruling: str
    explanation: str
    abstained: bool
    confidence: Literal["high", "medium", "low"]
    cited_chunk_ids: list[str]
    invalid_citation_ids: list[str]
    retrieved_chunks: list[RetrievedChunk]
    trace: list[TraceStep]
    llm_latency_ms: float
    wait_ms: float
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    parse_error: str | None = None
    cache_hits: int = 0
    api_calls: int = 0
    verified: bool | None = None
    verification_reason: str | None = None
    retried: bool = False
    final_context_ids: list[str] = Field(default_factory=list)


class AskRequest(BaseModel):
    """Question and optional per-request pipeline configuration."""

    question: str
    config: PipelineConfig | None = None
    metadata_filters: dict[str, str | int | list[str | int]] | None = None


class AskResponse(BaseModel):
    """Stable API response returned by the RAG pipeline."""

    ruling: str
    explanation: str
    abstained: bool
    confidence: Literal["high", "medium", "low"]
    verified: bool
    verification_reason: str | None = None
    retried: bool = False
    final_context_ids: list[str] = Field(default_factory=list)
    freshness_note: str | None = None
    citations: list[Citation]
    retrieved_chunks: list[Chunk]
    trace: list[TraceStep]
    latency_ms: float
    cost_usd: float


class ExpectedCitation(BaseModel):
    """A source, Law and clause expected for one golden question."""

    source: str
    law: str | None = None
    clause: str


class GoldenItem(BaseModel):
    """One evaluation example, including optional split information."""

    id: str
    difficulty: Literal["easy", "medium", "brutal"]
    category: str
    question: str
    expected_ruling: str
    expected_citations: list[ExpectedCitation]
    answerable: bool
    split: str = "dev"
