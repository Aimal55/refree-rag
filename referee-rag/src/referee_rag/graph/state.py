"""LangGraph state definition for the retrieval pipeline."""

from typing import TypedDict

from ..schemas import Chunk, PipelineConfig, TraceStep


class GraphState(TypedDict, total=False):
    """Mutable state shared across pipeline nodes."""

    question: str
    config: PipelineConfig
    chunks: list[Chunk]
    ruling: str
    explanation: str
    abstained: bool
    confidence: str
    verified: bool
    citations: list
    trace: list[TraceStep]
    cost_usd: float
