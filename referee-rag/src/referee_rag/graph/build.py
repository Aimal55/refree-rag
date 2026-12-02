"""LangGraph construction for the two-node retrieval baseline."""

from langgraph.graph import END, START, StateGraph

from .nodes import Retriever, StructuredModel, generate_node, retrieve_node
from .state import GraphState


def build_graph(retriever: Retriever, llm: StructuredModel):
    """Build the fixed retrieve-then-generate graph."""

    graph = StateGraph(GraphState)
    graph.add_node("retrieve", retrieve_node(retriever))
    graph.add_node("generate", generate_node(llm))
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    return graph.compile()
