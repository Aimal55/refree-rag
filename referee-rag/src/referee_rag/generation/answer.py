"""Structured answer generation from retrieved context."""

from typing import Protocol

from pydantic import BaseModel, Field

from ..schemas import Chunk, Citation


class AnswerModel(BaseModel):
    """Internal structured result from the language model."""

    ruling: str
    explanation: str
    abstained: bool
    confidence: str
    citations: list[Citation] = Field(default_factory=list)


class StructuredLLM(Protocol):
    """Minimal interface for structured generation."""

    def with_structured_output(self, schema: type[BaseModel]) -> object:
        """Bind a Pydantic output schema."""
        ...


def format_context(chunks: list[Chunk]) -> str:
    """Format citations and text for the prompt."""

    lines: list[str] = []
    for chunk in chunks:
        lines.append(
            f"[id={chunk.id}] source={chunk.source} Law={chunk.law} clause={chunk.clause}\n{chunk.text}"
        )
    return "\n\n".join(lines)


def estimate_cost(response: object) -> float:
    """Estimate cost from LangChain usage metadata when exposed."""

    usage = getattr(response, "usage_metadata", None)
    if not usage:
        return 0.0
    input_tokens = int(usage.get("input_tokens", 0))
    output_tokens = int(usage.get("output_tokens", 0))
    input_cost_per_token = 3.0 / 1_000_000
    output_cost_per_token = 15.0 / 1_000_000
    return input_tokens * input_cost_per_token + output_tokens * output_cost_per_token
