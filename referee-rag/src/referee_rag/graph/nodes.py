"""Fixed-shape retrieval, generation, and verification graph nodes."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Protocol

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, ValidationError

from ..generation.answer import AnswerModel, format_context
from ..generation.decompose import RewriteQueries, parse_rewrite_result, rewrite_prompt
from ..generation.prompts import (
    ANSWER_RETRY_INSTRUCTION,
    VERIFY_PROMPT,
    answer_prompt_for,
)
from ..generation.verify import (
    VerificationResult,
    format_verification_context,
    verification_passed,
)
from ..ingestion.crossrefs import read_crossrefs
from ..retrieval.expand import expand_cross_references
from ..retrieval.hybrid import reciprocal_rank_fusion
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
        """Return ranked chunks."""


class StructuredModel(Protocol):
    """Minimal interface required by structured generation nodes."""

    def with_structured_output(
        self,
        schema: type[BaseModel],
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


def _usage(result: object) -> tuple[int, int, float, float, int, int]:
    raw = result.get("raw") if isinstance(result, dict) else None
    usage = getattr(raw, "usage_metadata", None)
    input_tokens = int(usage.get("input_tokens", 0)) if isinstance(usage, dict) else 0
    output_tokens = int(usage.get("output_tokens", 0)) if isinstance(usage, dict) else 0
    metadata = result if isinstance(result, dict) else {}
    return (
        input_tokens,
        output_tokens,
        float(metadata.get("_llm_latency_ms", 0.0)),
        float(metadata.get("_wait_ms", 0.0)),
        int(bool(metadata.get("_cache_hit"))),
        int(metadata.get("_api_calls", 0)),
    )


def _add_usage(state: GraphState, result: object) -> tuple[int, int, float, float, int, int]:
    values = _usage(result)
    state["input_tokens"] = int(state.get("input_tokens", 0)) + values[0]
    state["output_tokens"] = int(state.get("output_tokens", 0)) + values[1]
    state["llm_latency_ms"] = float(state.get("llm_latency_ms", 0.0)) + values[2]
    state["wait_ms"] = float(state.get("wait_ms", 0.0)) + values[3]
    state["cache_hits"] = int(state.get("cache_hits", 0)) + values[4]
    state["api_calls"] = int(state.get("api_calls", 0)) + values[5]
    return values


def _parse_structured(
    result: object,
    schema: type[BaseModel],
) -> tuple[BaseModel | None, str | None]:
    parse_error: str | None = None
    payload: Any = result
    if isinstance(result, dict):
        if result.get("parsing_error") is not None:
            parse_error = str(result["parsing_error"])
            return None, parse_error
        payload = result.get("parsed")
        if payload is None and set(result) & set(schema.model_fields):
            payload = result
    try:
        return (
            payload if isinstance(payload, schema) else schema.model_validate(payload),
            None,
        )
    except (TypeError, ValueError, ValidationError) as error:
        return None, str(error)


def rewrite_node(llm: StructuredModel):
    """Rewrite a question when enabled; otherwise preserve state and trace a skip."""

    def node(state: GraphState) -> GraphState:
        started = time.perf_counter()
        if not state["config"].decomposition:
            state["query_variants"] = [state["question"]]
            _append_trace(
                state,
                TraceStep(
                    name="rewrite",
                    status="skipped",
                    duration_ms=(time.perf_counter() - started) * 1000,
                    detail="decomposition disabled",
                ),
            )
            return state

        result = llm.with_structured_output(
            RewriteQueries, method="json_schema", include_raw=True
        ).invoke([HumanMessage(content=rewrite_prompt(state["question"]))])
        input_tokens, output_tokens, llm_ms, wait_ms, cache_hits, api_calls = _add_usage(
            state, result
        )
        queries, parse_error = parse_rewrite_result(result, state["question"])
        state["query_variants"] = queries
        if parse_error:
            state["parse_error"] = parse_error
            state["rewrite_parse_error"] = parse_error
        _append_trace(
            state,
            TraceStep(
                name="rewrite",
                status="error" if parse_error else "done",
                duration_ms=(time.perf_counter() - started) * 1000,
                detail=(
                    f"queries={queries}; input_tokens={input_tokens}; "
                    f"output_tokens={output_tokens}; llm_latency_ms={llm_ms:.1f}; "
                    f"wait_ms={wait_ms:.1f}; cache_hits={cache_hits}; "
                    f"api_calls={api_calls}"
                    + (f"; parse_error={parse_error}" if parse_error else "")
                ),
            ),
        )
        return state

    return node


def _rank_queries(
    retriever: Retriever,
    queries: list[str],
    top_k: int,
    filters: dict[str, str | int | list[str | int]] | None,
) -> list[Chunk]:
    rankings: list[list[Chunk]] = []
    ranked_method = getattr(retriever, "retrieve_ranked", None)
    for query in queries:
        if callable(ranked_method):
            rankings.append(ranked_method(query, top_k, filters=filters))
        else:
            rankings.append(retriever.retrieve(query, top_k, filters=filters))
    if len(rankings) == 1:
        return rankings[0][:top_k]
    return reciprocal_rank_fusion(rankings, k=60, limit=top_k)


def _with_supersedes(
    retriever: Retriever,
    ranked: list[Chunk],
    enabled: bool,
) -> list[Chunk]:
    expand = getattr(retriever, "expand_supersedes", None)
    if not enabled or not callable(expand):
        return ranked
    return expand(ranked)


def _retrieve_context(
    retriever: Retriever,
    queries: list[str],
    top_k: int,
    filters: dict[str, str | int | list[str | int]] | None,
    source_priority: bool,
) -> tuple[list[Chunk], list[Chunk]]:
    ranked = _rank_queries(retriever, queries, top_k, filters)
    return ranked, _with_supersedes(retriever, ranked, source_priority)


def retrieve_node(retriever: Retriever):
    """Retrieve and fuse query rankings, then apply supersedes injection."""

    def node(state: GraphState) -> GraphState:
        started = time.perf_counter()
        queries = state.get("query_variants") or [state["question"]]
        ranked, context = _retrieve_context(
            retriever,
            queries,
            state["config"].top_k,
            state.get("metadata_filters"),
            state["config"].source_priority,
        )
        ranked_ids = {chunk.id for chunk in ranked}
        injected_ids = [
            chunk.id for chunk in context
            if chunk.id not in ranked_ids and "supersedes_inject" in chunk.found_by
        ]
        state["ranked_chunks"] = ranked
        state["chunks"] = context
        state["supersedes_injected_ids"] = injected_ids
        _append_trace(
            state,
            TraceStep(
                name="retrieve",
                status="done",
                duration_ms=(time.perf_counter() - started) * 1000,
                detail=(
                    f"queries={queries}; top_k={len(ranked)}; "
                    f"supersedes_injected={injected_ids}"
                ),
            ),
        )
        return state

    return node


def _apply_cross_references(
    state: GraphState,
    retriever: Retriever,
    database_path: Path,
) -> list[str]:
    all_chunks_method = getattr(retriever, "all_indexed_chunks", None)
    if not callable(all_chunks_method):
        raise TypeError("Cross-reference expansion requires indexed chunk lookup.")
    all_chunks = all_chunks_method()
    context, added_ids = expand_cross_references(
        state.get("ranked_chunks", []),
        state.get("chunks", []),
        read_crossrefs(database_path),
        all_chunks,
    )
    state["chunks"] = context
    state["cross_ref_expanded_ids"] = added_ids
    return added_ids


def cross_ref_node(retriever: Retriever, database_path: Path):
    """Expand explicit outgoing cross-references when enabled."""

    def node(state: GraphState) -> GraphState:
        started = time.perf_counter()
        if not state["config"].cross_ref:
            state["cross_ref_expanded_ids"] = []
            _append_trace(
                state,
                TraceStep(
                    name="cross_ref",
                    status="skipped",
                    duration_ms=(time.perf_counter() - started) * 1000,
                    detail="cross-reference expansion disabled",
                ),
            )
            return state
        added_ids = _apply_cross_references(state, retriever, database_path)
        _append_trace(
            state,
            TraceStep(
                name="cross_ref",
                status="done",
                duration_ms=(time.perf_counter() - started) * 1000,
                detail=f"expanded_ids={added_ids}",
            ),
        )
        return state

    return node


def _generate_answer(
    state: GraphState,
    llm: StructuredModel,
    *,
    trace_name: str,
) -> GraphState:
    started = time.perf_counter()
    prompt = answer_prompt_for(state["config"].prompt_version).format(
        question=state["question"],
        context=format_context(state.get("chunks", [])),
    )
    retry_note = state.get("retry_note")
    if retry_note:
        prompt += f"\nVerifier's note: {retry_note}\nReconsider the ruling."
    structured = llm.with_structured_output(
        AnswerModel, method="json_schema", include_raw=True
    )
    answer: AnswerModel | None = None
    parse_error: str | None = None
    used = [0, 0, 0.0, 0.0, 0, 0]
    for attempt in range(2):
        result = structured.invoke([HumanMessage(content=prompt)])
        call_usage = _add_usage(state, result)
        used = [
            used[0] + call_usage[0],
            used[1] + call_usage[1],
            used[2] + call_usage[2],
            used[3] + call_usage[3],
            used[4] + call_usage[4],
            used[5] + call_usage[5],
        ]
        parsed, parse_error = _parse_structured(result, AnswerModel)
        if isinstance(parsed, AnswerModel):
            answer = parsed
            break
        if attempt == 0:
            prompt += ANSWER_RETRY_INSTRUCTION

    if answer is None:
        state.update(
            ruling="I could not produce a structured ruling.",
            explanation="The answer could not be parsed after one retry.",
            abstained=True,
            confidence="low",
            cited_chunk_ids=[],
            invalid_citation_ids=[],
            answer_parse_error=parse_error or "Structured answer parsing failed twice.",
        )
        state["parse_error"] = (
            parse_error or state.get("rewrite_parse_error")
            or "Structured answer parsing failed twice."
        )
        status = "error"
    else:
        retrieved_ids = {chunk.id for chunk in state.get("chunks", [])}
        state.update(
            ruling=answer.ruling,
            explanation=answer.explanation,
            abstained=answer.abstained,
            confidence=answer.confidence,
            cited_chunk_ids=answer.cited_chunk_ids,
            invalid_citation_ids=[
                chunk_id for chunk_id in answer.cited_chunk_ids
                if chunk_id not in retrieved_ids
            ],
        )
        if not state.get("rewrite_parse_error"):
            state["parse_error"] = None
        status = "done"
    state["final_context_ids"] = [chunk.id for chunk in state.get("chunks", [])]
    state.pop("retry_note", None)
    _append_trace(
        state,
        TraceStep(
            name=trace_name,
            status=status,
            duration_ms=(time.perf_counter() - started) * 1000,
            detail=(
                f"input_tokens={used[0]}; output_tokens={used[1]}; "
                f"llm_latency_ms={used[2]:.1f}; wait_ms={used[3]:.1f}; "
                f"cache_hits={used[4]}; api_calls={used[5]}"
                + (f"; parse_error={parse_error}" if answer is None else "")
            ),
        ),
    )
    return state


def generate_node(llm: StructuredModel):
    """Generate an answer from the original question and final context."""

    def node(state: GraphState) -> GraphState:
        return _generate_answer(state, llm, trace_name="generate")

    return node


def _verify_once(
    state: GraphState,
    llm: StructuredModel,
    *,
    trace_name: str,
) -> tuple[VerificationResult | None, str | None]:
    started = time.perf_counter()
    cited_ids = set(state.get("cited_chunk_ids", []))
    cited_chunks = [
        chunk for chunk in state.get("chunks", []) if chunk.id in cited_ids
    ]
    prompt = VERIFY_PROMPT.format(
        question=state["question"],
        ruling=state.get("ruling", ""),
        explanation=state.get("explanation", ""),
        context=format_verification_context(cited_chunks, state.get("chunks", [])),
    )
    result = llm.with_structured_output(
        VerificationResult, method="json_schema", include_raw=True
    ).invoke([HumanMessage(content=prompt)])
    input_tokens, output_tokens, llm_ms, wait_ms, cache_hits, api_calls = _add_usage(state, result)
    parsed, parse_error = _parse_structured(result, VerificationResult)
    valid = isinstance(parsed, VerificationResult)
    if valid:
        valid = {item.chunk_id for item in parsed.cited_chunks} == cited_ids
    passed = bool(valid and verification_passed(parsed))
    reason = (
        parsed.reason if isinstance(parsed, VerificationResult)
        else f"Verification parse error: {parse_error}"
    )
    _append_trace(
        state,
        TraceStep(
            name=trace_name,
            status="done" if valid else "error",
            duration_ms=(time.perf_counter() - started) * 1000,
            detail=(
                f"passed={passed}; reason={reason}; input_tokens={input_tokens}; "
                f"output_tokens={output_tokens}; llm_latency_ms={llm_ms:.1f}; "
                f"wait_ms={wait_ms:.1f}; cache_hits={cache_hits}; "
                f"api_calls={api_calls}"
            ),
        ),
    )
    return parsed if isinstance(parsed, VerificationResult) else None, (
        reason if passed else reason
    )


def verify_node(
    llm: StructuredModel,
    generator_llm: StructuredModel,
    retriever: Retriever,
    database_path: Path,
):
    """Verify once, retry generation/retrieval at most once, then fail closed."""

    def node(state: GraphState) -> GraphState:
        started = time.perf_counter()
        if not state["config"].verify:
            state["verified"] = None
            state["verification_reason"] = None
            state["retried"] = False
            _append_trace(
                state,
                TraceStep(
                    name="verify",
                    status="skipped",
                    duration_ms=(time.perf_counter() - started) * 1000,
                    detail="verification disabled",
                ),
            )
            return state
        if state.get("abstained"):
            state["verified"] = None
            state["verification_reason"] = "Skipped because the answer abstained."
            state["retried"] = False
            _append_trace(
                state,
                TraceStep(
                    name="verify",
                    status="skipped",
                    duration_ms=(time.perf_counter() - started) * 1000,
                    detail="original answer abstained",
                ),
            )
            return state

        verification, reason = _verify_once(state, llm, trace_name="verify")
        passed = verification is not None and verification_passed(verification)
        if passed and {item.chunk_id for item in verification.cited_chunks} == set(
            state.get("cited_chunk_ids", [])
        ):
            state["verified"] = True
            state["verification_reason"] = verification.reason
            state["retried"] = False
            return state

        state["retried"] = True
        state["retry_note"] = reason or "The verifier could not confirm full support."
        retry_started = time.perf_counter()
        ranked, context = _retrieve_context(
            retriever,
            state.get("query_variants") or [state["question"]],
            state["config"].top_k * 2,
            state.get("metadata_filters"),
            state["config"].source_priority,
        )
        state["ranked_chunks"] = ranked
        state["chunks"] = context
        _append_trace(
            state,
            TraceStep(
                name="retrieve_retry",
                status="done",
                duration_ms=(time.perf_counter() - retry_started) * 1000,
                detail=f"top_k={len(ranked)}; supersedes_injected="
                f"{[c.id for c in context if c.id not in {x.id for x in ranked}]}",
            ),
        )
        if state["config"].cross_ref:
            crossref_started = time.perf_counter()
            expanded_ids = _apply_cross_references(state, retriever, database_path)
            _append_trace(
                state,
                TraceStep(
                    name="cross_ref_retry",
                    status="done",
                    duration_ms=(time.perf_counter() - crossref_started) * 1000,
                    detail=f"expanded_ids={expanded_ids}",
                ),
            )
        _generate_answer(state, generator_llm, trace_name="generate_retry")
        retry_verification: VerificationResult | None = None
        retry_reason = "Retry answer abstained; verification was skipped."
        if not state.get("abstained"):
            retry_verification, retry_reason = _verify_once(
                state, llm, trace_name="verify_retry"
            )
        retry_passed = (
            retry_verification is not None
            and verification_passed(retry_verification)
            and {item.chunk_id for item in retry_verification.cited_chunks}
            == set(state.get("cited_chunk_ids", []))
        )
        state["verified"] = bool(retry_passed)
        state["verification_reason"] = (
            retry_verification.reason if retry_passed else retry_reason
        )
        state["final_context_ids"] = [chunk.id for chunk in state.get("chunks", [])]
        if not retry_passed:
            state.update(
                ruling="Unable to provide a confident ruling.",
                explanation="the retrieved rules do not support a confident answer",
                abstained=True,
                confidence="low",
                cited_chunk_ids=[],
                invalid_citation_ids=[],
            )
        return state

    return node
