"""LangGraph construction for the fixed retrieve-to-answer pipeline."""

from langgraph.graph import END, START, StateGraph

from ..schemas import PipelineConfig
from .nodes import (
    cross_ref_node,
    generate_node,
    metadata_filter_node,
    retrieve_node,
    rerank_node,
    verify_node,
)
from .state import GraphState


def build_graph(retriever: object, llm: object):
    """Build the fixed graph; disabled techniques remain pass-through nodes."""

    graph = StateGraph(GraphState)
    graph.add_node("retrieve", retrieve_node(retriever))
    graph.add_node("metadata_filter", metadata_filter_node)
    graph.add_node("rerank", rerank_node)
    graph.add_node("cross_ref", cross_ref_node)
    graph.add_node("verify", verify_node)
    graph.add_node("generate", generate_node(llm))
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "metadata_filter")
    graph.add_edge("metadata_filter", "rerank")
    graph.add_edge("rerank", "cross_ref")
    graph.add_edge("cross_ref", "verify")
    graph.add_edge("verify", "generate")
    graph.add_edge("generate", END)
    return graph.compile()
