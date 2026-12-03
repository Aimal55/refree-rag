"""Retriever interface for dependency-injected retrieval implementations."""

from typing import Protocol

from ..schemas import Chunk


class Retriever(Protocol):
    """Protocol for retrieving chunks for a question."""

    def retrieve(
        self,
        query: str,
        top_k: int,
        filters: dict[str, str | int | list[str | int]] | None = None,
    ) -> list[Chunk]:
        """Return the most relevant chunks."""
        ...
