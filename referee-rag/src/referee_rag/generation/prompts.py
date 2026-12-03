"""Versioned prompts for answer generation and ruling evaluation."""

PROMPT_VERSION = "gen_v1"
JUDGE_PROMPT_VERSION = "judge_v1"

ANSWER_RETRY_INSTRUCTION = (
    "\nThe previous response could not be parsed as the required structured answer. "
    "Return a valid object matching the schema."
)
JUDGE_RETRY_INSTRUCTION = (
    "\nThe previous response was not valid structured output. "
    "Return a valid object matching the required schema."
)

ANSWER_PROMPT = """You are a football referee assistant.
Answer only from the provided context. Do not use outside knowledge or invent a rule.
Give one short ruling sentence, then an explanation. Cite only retrieved chunk IDs
that support the answer. If the context does not contain enough information, set
abstained=true and say that the provided context is insufficient. Do not prefer one
source over another when sources appear to conflict.

Question:
{question}

Context:
{context}
"""

ANSWER_PROMPT_GEN_V2 = """You are a football referee assistant.
Answer only from the provided context. Do not use outside knowledge or invent a rule.
Give one short ruling sentence, then an explanation. Cite only retrieved chunk IDs
that support the answer. If the context does not contain enough information, set
abstained=true and say that the provided context is insufficient.
Circulars are newer than the Laws book. When a circular chunk amends a book chunk,
follow the circular and say so. If the circular text is marked as a competition
option, say that it applies only where the competition has adopted it. Trials are
experiments, not rules; say so when relying on one.

Question:
{question}

Context:
{context}
"""


def answer_prompt_for(version: str) -> str:
    """Return a supported answer prompt by its configured version."""

    if version == "gen_v1":
        return ANSWER_PROMPT
    if version == "gen_v2":
        return ANSWER_PROMPT_GEN_V2
    raise ValueError(f"Unknown answer prompt version: {version}")


JUDGE_PROMPT = """Evaluate whether the candidate ruling matches the expected ruling.
Judge only the main decision, restart and sanction. Correct means all match; partially
correct means the main decision is right but an important element is missing; any
contradiction is incorrect. Extra correct detail is acceptable. Give one sentence
explaining the verdict.

Question:
{question}

Expected ruling:
{expected_ruling}

Candidate ruling:
{ruling}

Candidate explanation:
{explanation}
"""
