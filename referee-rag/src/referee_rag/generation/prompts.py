"""Centralized answer-generation prompts and prompt version."""

PROMPT_VERSION = "baseline-v1"

ANSWER_PROMPT = """You are an assistant answering questions about the IFAB Laws of the Game.
Answer only from the provided context. Cite Law and clause for every factual claim.
If the context does not contain enough information, set abstained=true and say so.
Do not invent law numbers, clauses, or rulings.

Question:
{question}

Context:
{context}
"""
