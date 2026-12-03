"""Structured answer schemas and context rendering."""

from typing import Literal

from pydantic import BaseModel, Field

from ..schemas import Chunk


class AnswerModel(BaseModel):
    """Fields required from the answer-generation model."""

    ruling: str = Field(description="One short sentence with the ruling.")
    explanation: str = Field(description="A concise explanation grounded in context.")
    abstained: bool
    confidence: Literal["high", "medium", "low"]
    cited_chunk_ids: list[str] = Field(
        description="IDs of retrieved chunks that support the response."
    )


class JudgeModel(BaseModel):
    """Verdict returned by the ruling evaluator."""

    verdict: Literal["correct", "partially_correct", "incorrect"]
    reason: str = Field(description="One sentence explaining the verdict.")


class FaithfulnessModel(BaseModel):
    """Verdict about whether an answer is grounded in its cited chunks."""

    verdict: Literal["supported", "partly_supported", "unsupported"]
    reason: str = Field(description="One short sentence explaining the verdict.")


def format_context(chunks: list[Chunk]) -> str:
    """Render source metadata and explicit amendment links before each chunk."""

    formatted: list[str] = []
    for chunk in chunks:
        lines = [f"[{chunk.id}] {chunk.source}, {chunk.clause}, {chunk.status}"]
        if chunk.supersedes:
            lines.append(f"amends: {', '.join(chunk.supersedes)}")
        amended_by = [
            other.id for other in chunks if chunk.id in other.supersedes
        ]
        if amended_by:
            lines.append(f"amended_by: {', '.join(dict.fromkeys(amended_by))}")
        if chunk.references:
            lines.append(f"references: {', '.join(chunk.references)}")
        lines.append(chunk.text)
        formatted.append("\n".join(lines))
    return "\n\n".join(formatted)
