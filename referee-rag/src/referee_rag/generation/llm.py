"""Anthropic chat-model factory and structured-output helpers."""

from langchain_anthropic import ChatAnthropic


def make_llm(model: str, temperature: float = 0.0) -> ChatAnthropic:
    """Create a generation model from configuration."""

    return ChatAnthropic(model=model, temperature=temperature)
