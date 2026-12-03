"""Structured support verification for generated rulings."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ..schemas import Chunk


class CitedChunkSupport(BaseModel):
    """Support assessment for one cited chunk."""

    chunk_id: str
    support: Literal["supports", "partly", "does_not_support"]


class VerificationResult(BaseModel):
    """Verifier's per-citation and whole-ruling assessment."""

    cited_chunks: list[CitedChunkSupport] = Field(default_factory=list)
    fully_supported: bool
    special_status_described: bool
    reason: str = Field(min_length=1, max_length=300)


def verification_passed(result: VerificationResult) -> bool:
    """A pass requires full support for the ruling and every cited chunk."""

    return result.fully_supported and result.special_status_described and all(
        entry.support == "supports" for entry in result.cited_chunks
    )


def format_verification_context(
    cited_chunks: list[Chunk],
    all_context: list[Chunk],
) -> str:
    """Render only cited chunk text and its amendment relationship labels."""

    formatted: list[str] = []
    cited_ids = {chunk.id for chunk in cited_chunks}
    for chunk in cited_chunks:
        lines = [f"[{chunk.id}]"]
        if chunk.supersedes:
            lines.append(f"amends: {', '.join(chunk.supersedes)}")
        amended_by = [
            other.id
            for other in all_context
            if other.id in cited_ids and chunk.id in other.supersedes
        ]
        if amended_by:
            lines.append(f"amended_by: {', '.join(dict.fromkeys(amended_by))}")
        lines.append(chunk.text)
        formatted.append("\n".join(lines))
    return "\n\n".join(formatted)
