"""Explicit LangGraph nodes for baseline and pass-through techniques."""

import time
from typing import Protocol

from langchain_core.messages import HumanMessage

from ..generation.answer import AnswerModel, format_context
from ..generation.prompts import ANSWER_PROMPT
from ..schemas import Citation, TraceStep
from .state import GraphState


class LLM(Protocol):
    """Minimal model protocol used by generation nodes."""

    def invoke(self, messages: list) -> object:
        """Invoke the model."""
        ...


def timed_node(name: str, state: GraphState, action: object) -> tuple[object, TraceStep]:
    """Run a node action and produce a timing trace step."""

    started = time.perf_counter()
    try:
        result = action(state)
        status = "done"
        detail = ""
    except NotImplementedError as exc:
        result = state
        status = "skipped"
        detail = str(exc)
    duration = (time.perf_counter() - started) * 1000
    return result, TraceStep(step=name, status=status, duration_ms=duration, detail=detail)


def retrieve_node(retriever: object):
    """Build a configured dense-retrieval node."""

    def node(state: GraphState) -> GraphState:
        config = state["config"]
        state["chunks"] = retriever.retrieve(state["question"], config.top_k)
        return state

    return node


def skipped_node(name: str, state: GraphState) -> GraphState:
    """Return state unchanged for disabled advanced techniques."""

    state["trace"] = state.get("trace", [])
    state["trace"].append(TraceStep(step=name, status="skipped", duration_ms=0.0, detail="disabled"))
    return state


def decomposition_node(state: GraphState) -> GraphState:
    """Pass through unless decomposition is enabled."""

    if not state["config"].decomposition:
        return skipped_node("decomposition", state)
    raise NotImplementedError("Query decomposition is not implemented.")


def metadata_filter_node(state: GraphState) -> GraphState:
    """Pass through unless metadata filtering is enabled."""

    if not state["config"].metadata_filter:
        return skipped_node("metadata_filter", state)
    raise NotImplementedError("Metadata filtering is not implemented.")


def rerank_node(state: GraphState) -> GraphState:
    """Pass through unless reranking is enabled."""

    if not state["config"].rerank:
        return skipped_node("rerank", state)
    raise NotImplementedError("Reranking is not implemented.")


def cross_ref_node(state: GraphState) -> GraphState:
    """Pass through unless cross-reference expansion is enabled."""

    if not state["config"].cross_ref:
        return skipped_node("cross_ref", state)
    raise NotImplementedError("Cross-reference expansion is not implemented.")


def verify_node(state: GraphState) -> GraphState:
    """Pass through unless verification is enabled."""

    if not state["config"].verify:
        return skipped_node("verify", state)
    return state


def generate_node(llm: object):
    """Build a structured answer-generation node."""

    def node(state: GraphState) -> GraphState:
        prompt = ANSWER_PROMPT.format(
            question=state["question"],
            context=format_context(state.get("chunks", [])),
        )
        structured = llm.with_structured_output(AnswerModel)
        response = structured.invoke([HumanMessage(content=prompt)])
        if isinstance(response, AnswerModel):
            answer = response
        else:
            answer = AnswerModel.model_validate(response)
        state.update(
            ruling=answer.ruling,
            explanation=answer.explanation,
            abstained=answer.abstained,
            confidence=answer.confidence,
            verified=False,
            citations=[Citation.model_validate(item) for item in answer.citations],
            cost_usd=float(state.get("cost_usd", 0.0)),
        )
        for citation in state["citations"]:
            for chunk in state["chunks"]:
                if chunk.id == citation.id:
                    chunk.cited = True
        state["trace"] = state.get("trace", [])
        state["trace"].append(TraceStep(step="generate", status="done", duration_ms=0.0))
        return state

    return node
