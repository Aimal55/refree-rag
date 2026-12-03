"""Local caching, per-model rate limiting and quota-aware retries."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from google.genai.errors import APIError
from langchain_core.messages import AIMessage
from pydantic import BaseModel


class DailyQuotaExhaustedError(RuntimeError):
    """Raised when Google reports that a model's daily quota is exhausted."""


class TransientModelRetriesExhausted(RuntimeError):
    """Raised after retrying transient model service errors."""


class RateLimiter:
    """Synchronous spacing between uncached requests for one model."""

    def __init__(
        self,
        requests_per_minute: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if requests_per_minute < 1:
            raise ValueError("requests_per_minute must be at least one.")
        self._interval = 60.0 / requests_per_minute
        self._clock = clock
        self._sleep = sleep
        self._last_request: float | None = None

    def wait(self) -> None:
        now = self._clock()
        if self._last_request is not None:
            remaining = self._interval - (now - self._last_request)
            if remaining > 0:
                self._sleep(remaining)
        self._last_request = self._clock()


def _input_for_cache(value: Any) -> Any:
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    if isinstance(value, dict):
        return {str(key): _input_for_cache(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_input_for_cache(item) for item in value]
    if hasattr(value, "type") and hasattr(value, "content"):
        return {"type": value.type, "content": _input_for_cache(value.content)}
    raise TypeError(f"Unsupported model input for cache key: {type(value).__name__}")


def _cache_payload(
    result: Any,
    *,
    llm_latency_ms: float,
    wait_ms: float,
    api_calls: int,
) -> dict[str, Any]:
    if isinstance(result, BaseModel):
        parsed = result.model_dump(mode="json")
        raw = None
        parsing_error = None
    elif isinstance(result, dict):
        parsed_result = result.get("parsed")
        parsed = (
            parsed_result.model_dump(mode="json")
            if isinstance(parsed_result, BaseModel)
            else parsed_result
        )
        raw_result = result.get("raw")
        raw = {
            "content": _input_for_cache(raw_result.content),
            "usage_metadata": _input_for_cache(
                getattr(raw_result, "usage_metadata", None)
            ),
        } if raw_result is not None else None
        parsing_error = (
            str(result["parsing_error"])
            if result.get("parsing_error") is not None
            else None
        )
    else:
        raise TypeError(
            "Structured model output must be a Pydantic model or an include_raw result."
        )
    return {
        "parsed": parsed,
        "raw": raw,
        "parsing_error": parsing_error,
        "llm_latency_ms": llm_latency_ms,
        "wait_ms": wait_ms,
        "api_calls": api_calls,
    }


def _restore_payload(
    payload: dict[str, Any],
    schema: type[BaseModel],
    cache_hit: bool,
) -> dict[str, Any]:
    parsed_data = payload.get("parsed")
    parsed = schema.model_validate(parsed_data) if parsed_data is not None else None
    raw_data = payload.get("raw")
    raw = (
        AIMessage(
            content=raw_data["content"],
            usage_metadata=raw_data.get("usage_metadata"),
        )
        if raw_data is not None
        else None
    )
    return {
        "raw": raw,
        "parsed": parsed,
        "parsing_error": payload.get("parsing_error"),
        "_cache_hit": cache_hit,
        "_llm_latency_ms": float(payload.get("llm_latency_ms", 0.0)),
        "_wait_ms": 0.0 if cache_hit else float(payload.get("wait_ms", 0.0)),
        "_api_calls": 0 if cache_hit else int(payload.get("api_calls", 0)),
    }


def _is_daily_quota_error(error: APIError) -> bool:
    message = f"{error} {getattr(error, 'response_json', '')}".casefold()
    return any(
        marker in message
        for marker in (
            "daily quota",
            "per day",
            "perday",
            "requests_per_day",
            "requestsperday",
            "per_day",
        )
    )


def _is_transient_api_error(error: APIError) -> bool:
    message = str(error).casefold()
    return error.code in {408, 429, 503, 504} or any(
        marker in message for marker in ("resource_exhausted", "unavailable")
    )


class CachedChatModel:
    """Wrap a LangChain chat model with disk caching and rate-limit handling."""

    def __init__(
        self,
        model: Any,
        *,
        model_name: str,
        prompt_version: str,
        temperature: float,
        cache_dir: Path,
        requests_per_minute: int,
        retries: int = 3,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self.model = model
        self.model_name = model_name
        self.prompt_version = prompt_version
        self.temperature = temperature
        self.cache_dir = cache_dir
        self.retries = retries
        self.requests_per_minute = requests_per_minute
        self.api_call_count = 0
        self._clock = clock
        self._sleep = sleep
        self._limiter = rate_limiter or RateLimiter(
            requests_per_minute, clock=clock, sleep=sleep
        )

    def for_prompt(self, prompt_version: str) -> CachedChatModel:
        """Create a prompt-versioned wrapper sharing this model's rate limiter."""

        return CachedChatModel(
            self.model,
            model_name=self.model_name,
            prompt_version=prompt_version,
            temperature=self.temperature,
            cache_dir=self.cache_dir,
            requests_per_minute=self.requests_per_minute,
            retries=self.retries,
            clock=self._clock,
            sleep=self._sleep,
            rate_limiter=self._limiter,
        )

    def with_structured_output(
        self,
        schema: type[BaseModel],
        *,
        method: str = "json_schema",
        include_raw: bool = True,
    ) -> CachedStructuredInvoker:
        runnable = self.model.with_structured_output(
            schema=schema,
            method=method,
            include_raw=include_raw,
        )
        return CachedStructuredInvoker(self, runnable, schema)


class CachedStructuredInvoker:
    """Invoke and persist one structured model call."""

    def __init__(self, owner: CachedChatModel, runnable: Any, schema: type[BaseModel]) -> None:
        self.owner = owner
        self.runnable = runnable
        self.schema = schema

    def invoke(self, model_input: Any) -> dict[str, Any]:
        cache_key_data = {
            "cache_format_version": 2,
            "model": self.owner.model_name,
            "prompt_version": self.owner.prompt_version,
            "temperature": self.owner.temperature,
            "schema": self.schema.__name__,
            "input": _input_for_cache(model_input),
        }
        serialized_key_data = json.dumps(
            cache_key_data,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        cache_key = hashlib.sha256(serialized_key_data.encode("utf-8")).hexdigest()
        cache_path = self.owner.cache_dir / f"{cache_key}.json"
        if cache_path.exists():
            return _restore_payload(
                json.loads(cache_path.read_text(encoding="utf-8")),
                self.schema,
                cache_hit=True,
            )

        llm_latency_ms = 0.0
        wait_ms = 0.0
        api_calls = 0
        for attempt in range(self.owner.retries + 1):
            wait_started = self.owner._clock()
            self.owner._limiter.wait()
            wait_ms += max(0.0, self.owner._clock() - wait_started) * 1000
            call_started = self.owner._clock()
            api_calls += 1
            self.owner.api_call_count += 1
            try:
                result = self.runnable.invoke(model_input)
            except APIError as error:
                llm_latency_ms += max(0.0, self.owner._clock() - call_started) * 1000
                if not _is_transient_api_error(error):
                    raise
                if _is_daily_quota_error(error):
                    raise DailyQuotaExhaustedError(
                        f"Daily quota exhausted for model {self.owner.model_name}, "
                        f"prompt version {self.owner.prompt_version}."
                    ) from error
                if attempt >= self.owner.retries:
                    raise TransientModelRetriesExhausted(
                        f"Transient API retries exhausted for model "
                        f"{self.owner.model_name}, prompt version "
                        f"{self.owner.prompt_version}."
                    ) from error
                wait_started = self.owner._clock()
                self.owner._sleep(float(2**attempt))
                wait_ms += max(0.0, self.owner._clock() - wait_started) * 1000
                continue
            except httpx.TimeoutException as error:
                llm_latency_ms += max(0.0, self.owner._clock() - call_started) * 1000
                if attempt >= self.owner.retries:
                    raise TransientModelRetriesExhausted(
                        f"Gemini request timed out for model {self.owner.model_name}, "
                        f"prompt version {self.owner.prompt_version}."
                    ) from error
                wait_started = self.owner._clock()
                self.owner._sleep(float(2**attempt))
                wait_ms += max(0.0, self.owner._clock() - wait_started) * 1000
                continue

            llm_latency_ms += max(0.0, self.owner._clock() - call_started) * 1000
            payload = _cache_payload(
                result,
                llm_latency_ms=llm_latency_ms,
                wait_ms=wait_ms,
                api_calls=api_calls,
            )
            self.owner.cache_dir.mkdir(parents=True, exist_ok=True)
            temporary_path = cache_path.with_suffix(f".{os.getpid()}.tmp")
            temporary_path.write_text(
                json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary_path, cache_path)
            return _restore_payload(payload, self.schema, cache_hit=False)

        raise RuntimeError("Structured model call ended without a result.")
