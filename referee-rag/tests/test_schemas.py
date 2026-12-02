"""Tests for shared Pydantic response schemas."""

from referee_rag.config import load_config
from referee_rag.schemas import AskResponse


def test_ask_response_shape() -> None:
    """The response model retains the public API contract."""

    response = AskResponse(
        ruling="Test ruling",
        explanation="Test explanation",
        abstained=False,
        confidence="high",
        verified=False,
        freshness_note=None,
        citations=[],
        retrieved_chunks=[],
        trace=[],
        latency_ms=1.0,
        cost_usd=0.0,
    )
    assert response.model_dump().keys() == AskResponse.model_json_schema()["properties"].keys()


def test_pipeline_config_uses_baseline_settings() -> None:
    """The baseline config uses five dense results and the configured model limits."""

    config = load_config("baseline")
    assert config.top_k == 5
    assert config.max_concurrency == 1
    assert config.requests_per_minute == {"generator": 5, "judge": 5}
