"""Retrieve and generate nodes for the baseline graph."""

from __future__ import annotations

import time
from typing import Any, Protocol

from langchain_core.messages import HumanMessage
from pydantic import ValidationError

from ..generation.answer import AnswerModel, format_context
from ..generation.prompts import ANSWER_RETRY_INSTRUCTION, answer_prompt_for
from ..schemas import Chunk, TraceStep
from .state import GraphState


class Retriever(Protocol):
    """Minimal interface required by the retrieval node."""

    def retrieve(
        self,
        question: str,
        top_k: int,
        filters: dict[str, str | int | list[str | int]] | None = None,
    ) -> list[Chunk]:
        """Return the top-ranked chunks."""


class StructuredModel(Protocol):
    """Minimal interface required by the generation node."""

    def with_structured_output(
        self,
        schema: type[AnswerModel],
        *,
        method: str = "json_schema",
        include_raw: bool = True,
    ) -> StructuredInvoker:
        """Return a structured-output runnable."""


class StructuredInvoker(Protocol):
    """Runnable returned for one Pydantic output schema."""

    def invoke(self, model_input: Any) -> object:
        """Return the raw and parsed model response."""


def _append_trace(state: GraphState, step: TraceStep) -> None:
    state.setdefault("trace", []).append(step)


def retrieve_node(retriever: Retriever):
    """Create the graph node that retrieves top-k chunks."""

    def node(state: GraphState) -> GraphState:
        started = time.perf_counter()
        chunks = retriever.retrieve(
            state["question"],
            state["config"].top_k,
            filters=state.get("metadata_filters"),
        )
        state["chunks"] = chunks
        _append_trace(
            state,
            TraceStep(
                name="retrieve",
                status="done",
                duration_ms=(time.perf_counter() - started) * 1000,
                detail=f"retrieved {len(chunks)} chunks",
            ),
        )
        return state

    return node


def _usage(result: object) -> tuple[int, int]:
    raw = result.get("raw") if isinstance(result, dict) else None
    usage = getattr(raw, "usage_metadata", None)
    if not isinstance(usage, dict):
        return 0, 0
    return int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))


def _parse_answer(result: object) -> tuple[AnswerModel | None, str | None]:
    if isinstance(result, AnswerModel):
        return result, None
    if isinstance(result, dict):
        parse_error = result.get("parsing_error")
        parsed = result.get("parsed")
        if parse_error is not None:
            return None, str(parse_error)
        if parsed is None and "ruling" in result:
            parsed = result
        if parsed is None:
            return None, "Structured output did not contain a parsed answer."
    else:
        parsed = result
    try:
        return AnswerModel.model_validate(parsed), None
    except ValidationError as error:
        return None, str(error)


def generate_node(llm: StructuredModel):
    """Create the graph node that generates and validates a structured answer."""

    def node(state: GraphState) -> GraphState:
        started = time.perf_counter()
        prompt = answer_prompt_for(state["config"].prompt_version).format(
            question=state["question"],
            context=format_context(state.get("chunks", [])),
        )
        structured = llm.with_structured_output(
            AnswerModel,
            method="json_schema",
            include_raw=True,
        )
        input_tokens = 0
        output_tokens = 0
        cache_hits = 0
        llm_latency_ms = 0.0
        wait_ms = 0.0
        answer: AnswerModel | None = None
        parse_error: str | None = None

        for attempt in range(2):
            result = structured.invoke([HumanMessage(content=prompt)])
            used_input, used_output = _usage(result)
            input_tokens += used_input
            output_tokens += used_output
            if isinstance(result, dict):
                if result.get("_cache_hit"):
                    cache_hits += 1
                llm_latency_ms += float(result.get("_llm_latency_ms", 0.0))
                wait_ms += float(result.get("_wait_ms", 0.0))
            answer, parse_error = _parse_answer(result)
            if answer is not None:
                break
            if attempt == 0:
                prompt += ANSWER_RETRY_INSTRUCTION

        state["input_tokens"] = input_tokens
        state["output_tokens"] = output_tokens
        state["cache_hits"] = cache_hits
        state["llm_latency_ms"] = llm_latency_ms
        state["wait_ms"] = wait_ms
        if answer is None:
            state.update(
                ruling="I could not produce a structured ruling.",
                explanation="The answer could not be parsed after one retry.",
                abstained=True,
                confidence="low",
                cited_chunk_ids=[],
                invalid_citation_ids=[],
                parse_error=parse_error or "Structured answer parsing failed twice.",
            )
            status = "error"
            detail = "parse_error"
        else:
            retrieved_ids = {chunk.id for chunk in state.get("chunks", [])}
            cited_ids = answer.cited_chunk_ids
            state.update(
                ruling=answer.ruling,
                explanation=answer.explanation,
                abstained=answer.abstained,
                confidence=answer.confidence,
                cited_chunk_ids=cited_ids,
                invalid_citation_ids=[
                    chunk_id for chunk_id in cited_ids if chunk_id not in retrieved_ids
                ],
                parse_error=None,
            )
            status = "done"
            detail = f"cache_hits={cache_hits}"

        _append_trace(
            state,
            TraceStep(
                name="generate",
                status=status,
                duration_ms=(time.perf_counter() - started) * 1000,
                detail=detail,
            ),
        )
        return state

    return node
