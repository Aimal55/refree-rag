"""Structured query rewriting for football-law retrieval."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator

from .prompts import REWRITE_PROMPT


class RewriteQueries(BaseModel):
    """At most three short retrieval queries."""

    queries: list[str] = Field(
        min_length=1,
        json_schema_extra={"maxItems": 3},
    )

    @field_validator("queries")
    @classmethod
    def validate_queries(cls, queries: list[str]) -> list[str]:
        cleaned = [query.strip() for query in queries]
        if any(not query or len(query) > 180 for query in cleaned):
            raise ValueError("Rewrite queries must be non-empty and at most 180 characters.")
        return cleaned


def rewrite_prompt(question: str) -> str:
    """Build the rewrite-only prompt without adding document text."""

    return REWRITE_PROMPT.format(question=question)


def parse_rewrite_result(
    result: object,
    original_question: str,
) -> tuple[list[str], str | None]:
    """Parse structured output and guarantee the original question is retained."""

    parse_error: str | None = None
    payload: Any = result
    if isinstance(result, dict):
        parse_error_value = result.get("parsing_error")
        if parse_error_value is not None:
            return [original_question], str(parse_error_value)
        payload = result.get("parsed")
        if payload is None and "queries" in result:
            payload = result
    try:
        parsed = (
            payload
            if isinstance(payload, RewriteQueries)
            else RewriteQueries.model_validate(payload)
        )
    except (TypeError, ValueError) as error:
        return [original_question], parse_error or str(error)

    queries = list(dict.fromkeys(parsed.queries))
    if original_question in queries:
        queries = [original_question, *(query for query in queries if query != original_question)]
    else:
        queries = [original_question, *queries]
    return queries[:3], parse_error
