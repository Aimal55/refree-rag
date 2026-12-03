"""LangGraph construction with fixed, config-gated technique nodes."""

from pathlib import Path

from langgraph.graph import END, START, StateGraph

from .nodes import (
    Retriever,
    StructuredModel,
    cross_ref_node,
    generate_node,
    retrieve_node,
    rewrite_node,
    verify_node,
)
from .state import GraphState


def build_graph(
    retriever: Retriever,
    llm: StructuredModel,
    *,
    rewrite_llm: StructuredModel | None = None,
    verifier_llm: StructuredModel | None = None,
    crossrefs_path: Path | None = None,
):
    """Build the same rewrite/retrieve/cross-ref/generate/verify graph shape."""

    refs_path = crossrefs_path or Path("data/processed/crossrefs.db")
    graph = StateGraph(GraphState)
    graph.add_node("rewrite", rewrite_node(rewrite_llm or llm))
    graph.add_node("retrieve", retrieve_node(retriever))
    graph.add_node("cross_ref", cross_ref_node(retriever, refs_path))
    graph.add_node(
        "generate",
        generate_node(llm),
    )
    graph.add_node(
        "verify",
        verify_node(verifier_llm or llm, llm, retriever, refs_path),
    )
    graph.add_edge(START, "rewrite")
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("retrieve", "cross_ref")
    graph.add_edge("cross_ref", "generate")
    graph.add_edge("generate", "verify")
    graph.add_edge("verify", END)
    return graph.compile()
