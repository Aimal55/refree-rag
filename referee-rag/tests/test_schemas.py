"""Tests for shared Pydantic response schemas."""

from referee_rag.schemas import AskResponse, PipelineConfig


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


def test_pipeline_config_defaults() -> None:
    """Pipeline defaults use a five-chunk dense baseline."""

    config = PipelineConfig()
    assert config.top_k == 5
