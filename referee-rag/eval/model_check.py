"""Verify that the configured Gemini model IDs are available to the API key."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google.genai.errors import APIError

from referee_rag.schemas import PipelineConfig


class MissingConfiguredModelsError(RuntimeError):
    """Raised when a configured model is not listed for this key."""

    def __init__(self, missing: list[str], available: list[str]) -> None:
        self.missing = missing
        self.available = available
        super().__init__("Configured Gemini model IDs are unavailable.")


class ModelListRequestError(RuntimeError):
    """Raised with a sanitized message when Google model listing fails."""


def model_ids_from_client(client: Any) -> list[str]:
    """Return normalized IDs from a Google GenAI models listing."""

    ids = {
        str(model.name).removeprefix("models/")
        for model in client.models.list()
        if getattr(model, "name", None)
    }
    return sorted(ids)


def filtered_model_ids(ids: list[str]) -> list[str]:
    """Select only model IDs containing flash or pro."""

    return sorted(
        model_id
        for model_id in ids
        if "flash" in model_id.casefold() or "pro" in model_id.casefold()
    )


def check_configured_models(
    config: PipelineConfig,
    *,
    root: Path,
    client_factory: Callable[..., Any] | None = None,
) -> list[str]:
    """Load credentials without displaying them, list allowed IDs and require exact matches."""

    load_dotenv(root / ".env", override=False)
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is unavailable. Set it in the repository .env before model checks."
        )
    if client_factory is None:
        from google import genai

        client_factory = genai.Client
    client = client_factory(api_key=api_key)
    try:
        ids = model_ids_from_client(client)
    except APIError:
        raise ModelListRequestError(
            "Google model listing failed. Check key access and try again."
        ) from None
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()
    filtered = filtered_model_ids(ids)
    print("MODEL_IDS_MATCHING_FLASH_OR_PRO")
    for model_id in filtered:
        print(model_id)
    verifier_model = config.verifier_model or config.generator_model
    configured = [config.generator_model, config.judge_model]
    if config.verify:
        configured.append(verifier_model)
    missing = [model_id for model_id in configured if model_id not in ids]
    roles = [
        ("generator", config.generator_model),
        ("judge", config.judge_model),
    ]
    if config.verify:
        roles.append(("verifier", verifier_model))
    for role, model_id in roles:
        print(f"{role}_model_available={str(model_id in ids).lower()}")
    if missing:
        raise MissingConfiguredModelsError(missing, filtered)
    return filtered
