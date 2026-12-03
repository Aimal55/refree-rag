"""Google Gemini model construction."""

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


def make_llm(
    model: str,
    *,
    temperature: float,
    thinking_level: str,
    max_output_tokens: int,
) -> Any:
    """Create a Gemini chat model from the baseline config."""

    from langchain_google_genai import ChatGoogleGenerativeAI

    repository_root = Path(__file__).resolve().parents[3]
    load_dotenv(repository_root / ".env", override=False)
    tracing_enabled = (
        bool(os.environ.get("LANGSMITH_API_KEY"))
        and os.environ.get("LANGSMITH_TRACING", "").casefold() in {"true", "1", "yes"}
    )
    if not tracing_enabled:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ.pop("LANGCHAIN_TRACING_V2", None)
    return ChatGoogleGenerativeAI(
        model=model,
        temperature=temperature,
        thinking_level=thinking_level,
        max_tokens=max_output_tokens,
        timeout=60,
        retries=0,
    )
