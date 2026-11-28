"""Shared Pydantic request, response, chunk, and evaluation models."""

from typing import Literal

from pydantic import BaseModel, Field


class PipelineConfig(BaseModel):
    """Feature flags and model choices for one pipeline run."""

    hybrid: bool = False
    metadata_filter: bool = False
    decomposition: bool = False
    cross_ref: bool = False
    rerank: bool = False
    verify: bool = False
    top_k: int = 5
    model: str = "claude-sonnet-4-20250514"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    prompt_version: str = "baseline-v1"


class Chunk(BaseModel):
    """A retrieved or indexed document chunk."""

    id: str
    source: str
    law: str
    law_title: str = ""
    clause: str = ""
    section_title: str = ""
    text: str
    context: str = ""
    priority: int = 100
    supersedes: list[str] = Field(default_factory=list)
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

    step: str
    status: Literal["done", "skipped"]
    duration_ms: float
    detail: str = ""


class AskRequest(BaseModel):
    """Question and optional per-request pipeline configuration."""

    question: str
    config: PipelineConfig | None = None


class AskResponse(BaseModel):
    """Stable API response returned by the RAG pipeline."""

    ruling: str
    explanation: str
    abstained: bool
    confidence: Literal["high", "medium", "low"]
    verified: bool
    freshness_note: str | None = None
    citations: list[Citation]
    retrieved_chunks: list[Chunk]
    trace: list[TraceStep]
    latency_ms: float
    cost_usd: float


class GoldenItem(BaseModel):
    """One evaluation example, including optional split information."""

    id: str
    category: str
    question: str
    expected_ruling: str
    expected_citations: list[str]
    answerable: bool
    split: str = "dev"
