"""Offline tests for LLM caching and quota retry behavior."""

from pathlib import Path
from typing import Any

import httpx
import pytest
from google.genai.errors import APIError
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from referee_rag.generation.runtime import CachedChatModel, DailyQuotaExhaustedError


class FakeStructuredOutput:
    def __init__(self, respond: Any) -> None:
        self.respond = respond

    def invoke(self, model_input: Any) -> dict[str, Any]:
        return self.respond(model_input)


class FakeChatModel:
    def __init__(self, respond: Any) -> None:
        self.respond = respond
        self.calls = 0

    def with_structured_output(
        self,
        schema: type[BaseModel],
        *,
        method: str,
        include_raw: bool,
    ) -> FakeStructuredOutput:
        assert method == "json_schema"
        assert include_raw

        def invoke(model_input: Any) -> dict[str, Any]:
            self.calls += 1
            return self.respond(model_input)

        return FakeStructuredOutput(invoke)


class ExampleOutput(BaseModel):
    value: int


def _success(_model_input: Any) -> dict[str, Any]:
    return {
        "parsed": ExampleOutput(value=7),
        "raw": AIMessage(
            content="",
            usage_metadata={
                "input_tokens": 2,
                "output_tokens": 1,
                "total_tokens": 3,
            },
        ),
        "parsing_error": None,
    }


def _cached_model(
    model: FakeChatModel,
    cache_dir: Path,
    *,
    sleep: Any = lambda _seconds: None,
    clock: Any = lambda: 0.0,
    retries: int = 0,
    requests_per_minute: int = 60,
) -> CachedChatModel:
    return CachedChatModel(
        model,
        model_name="fake-model",
        prompt_version="fake_v1",
        temperature=0.0,
        cache_dir=cache_dir,
        requests_per_minute=requests_per_minute,
        retries=retries,
        sleep=sleep,
        clock=clock,
    )


def test_structured_output_is_cached_with_usage_metadata(tmp_path: Path) -> None:
    """A second identical call restores parsed output without invoking the model."""

    first_model = FakeChatModel(_success)
    first = _cached_model(first_model, tmp_path).with_structured_output(ExampleOutput)
    first_result = first.invoke("same full input")
    assert first_model.calls == 1
    assert first_result["raw"].usage_metadata == {
        "input_tokens": 2,
        "output_tokens": 1,
        "total_tokens": 3,
    }

    forbidden_model = FakeChatModel(
        lambda _input: (_ for _ in ()).throw(AssertionError("cache should avoid invocation"))
    )
    second = _cached_model(forbidden_model, tmp_path).with_structured_output(ExampleOutput)
    cached_result = second.invoke("same full input")
    assert forbidden_model.calls == 0
    assert cached_result["parsed"] == ExampleOutput(value=7)
    assert cached_result["_cache_hit"]
    assert cached_result["raw"].usage_metadata == {
        "input_tokens": 2,
        "output_tokens": 1,
        "total_tokens": 3,
    }


def test_cache_preserves_original_llm_latency(tmp_path: Path) -> None:
    """Cache hits retain model-call time while adding no rate-limit wait."""

    now = [5.0]

    def timed_success(model_input: Any) -> dict[str, Any]:
        now[0] += 0.025
        return _success(model_input)

    first_model = FakeChatModel(timed_success)
    first = _cached_model(
        first_model,
        tmp_path,
        clock=lambda: now[0],
    ).with_structured_output(ExampleOutput)
    first_result = first.invoke("timed input")
    assert first_result["_llm_latency_ms"] == pytest.approx(25.0)
    assert first_result["_wait_ms"] == pytest.approx(0.0)

    cache_hit = _cached_model(
        FakeChatModel(_success),
        tmp_path,
        clock=lambda: now[0],
    ).with_structured_output(ExampleOutput).invoke("timed input")
    assert cache_hit["_cache_hit"]
    assert cache_hit["_llm_latency_ms"] == pytest.approx(25.0)
    assert cache_hit["_wait_ms"] == pytest.approx(0.0)


def test_cache_key_includes_new_prompt_versions(tmp_path: Path) -> None:
    """Rewrite and verification prompts do not share cached structured responses."""

    model = FakeChatModel(_success)
    base = _cached_model(model, tmp_path)
    rewrite = base.for_prompt("rewrite_v1").with_structured_output(ExampleOutput)
    verify = base.for_prompt("verify_v1").with_structured_output(ExampleOutput)
    rewrite.invoke("same full input")
    verify.invoke("same full input")
    assert model.calls == 2
    assert len(list(tmp_path.glob("*.json"))) == 2
    base.for_prompt("rewrite_v1").with_structured_output(ExampleOutput).invoke(
        "same full input"
    )
    assert model.calls == 2


def test_rate_limit_error_retries_with_backoff(tmp_path: Path) -> None:
    """A fake 429 is retried and then returns the structured response."""

    call_count = 0
    now = [0.0]
    waits: list[float] = []

    def respond(_model_input: Any) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        now[0] += 0.01
        if call_count == 1:
            raise APIError(
                429,
                {"error": {"message": "RESOURCE_EXHAUSTED, retry later"}},
            )
        return _success(_model_input)

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        now[0] += seconds

    model = FakeChatModel(respond)
    wrapped = _cached_model(
        model,
        tmp_path,
        sleep=sleep,
        clock=lambda: now[0],
        retries=1,
        requests_per_minute=5,
    )
    result = wrapped.with_structured_output(ExampleOutput).invoke("retry input")
    assert result["parsed"] == ExampleOutput(value=7)
    assert model.calls == 2
    assert 1.0 in waits
    assert result["_llm_latency_ms"] == pytest.approx(20.0)
    assert result["_wait_ms"] == pytest.approx(11_990.0)


def test_daily_quota_error_stops_without_retry(tmp_path: Path) -> None:
    """A per-day quota response is surfaced as a resumable stop condition."""

    def respond(_model_input: Any) -> dict[str, Any]:
        raise APIError(
            429,
            {"error": {"message": "Quota exceeded for requestsPerDay"}},
        )

    model = FakeChatModel(respond)
    wrapped = _cached_model(model, tmp_path, retries=2)
    with pytest.raises(DailyQuotaExhaustedError):
        wrapped.with_structured_output(ExampleOutput).invoke("daily quota input")
    assert model.calls == 1


def test_temporary_unavailable_error_retries(tmp_path: Path) -> None:
    """A fake temporary 503 is retried using the transient-error backoff."""

    call_count = 0

    def respond(_model_input: Any) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise APIError(
                503,
                {"error": {"message": "UNAVAILABLE, try again later"}},
            )
        return _success(_model_input)

    model = FakeChatModel(respond)
    wrapped = _cached_model(model, tmp_path, retries=1)
    result = wrapped.with_structured_output(ExampleOutput).invoke("temporary outage")
    assert result["parsed"] == ExampleOutput(value=7)
    assert model.calls == 2


def test_http_timeout_retries_with_backoff(tmp_path: Path) -> None:
    call_count = 0
    now = [0.0]

    def respond(model_input: Any) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise httpx.ReadTimeout("fake timeout")
        now[0] += 0.01
        return _success(model_input)

    def sleep(seconds: float) -> None:
        now[0] += seconds

    model = FakeChatModel(respond)
    wrapped = _cached_model(
        model,
        tmp_path,
        clock=lambda: now[0],
        sleep=sleep,
        retries=1,
        requests_per_minute=60,
    )
    result = wrapped.with_structured_output(ExampleOutput).invoke("timeout input")
    assert result["parsed"] == ExampleOutput(value=7)
    assert result["_api_calls"] == 2
    assert result["_wait_ms"] == pytest.approx(1000.0)
